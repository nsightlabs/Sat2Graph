import numpy as np
import random
import pickle
import math
import json
import scipy.ndimage
import imageio.v2 as imageio


image_size = 256
vector_norm = 25.0


# angle is in degrees
def rotate(sat_img, gt_seg, neighbors, samplepoints, angle=0, size=2048, margin=256):

	mask = np.zeros(np.shape(gt_seg))
	mask[margin:size-margin, margin:size-margin] = 1

	sat_img = scipy.ndimage.rotate(sat_img, angle, reshape=False)
	gt_seg = scipy.ndimage.rotate(gt_seg, angle, reshape=False)
	mask = scipy.ndimage.rotate(mask, angle, reshape=False)

	new_neighbors = {}
	new_samplepoints = {}

	def transfer(pos, angle):
		x = pos[0] - int(size/2)
		y = pos[1] - int(size/2)

		new_x = x * math.cos(math.radians(angle)) - y * math.sin(math.radians(angle))
		new_y = x * math.sin(math.radians(angle)) + y * math.cos(math.radians(angle))

		return (int(new_x + int(size/2)), int(new_y + int(size/2)))

	def inrange(pos, m):
		return m <= pos[0] <= size-1-m and m <= pos[1] <= size-1-m

	for k, n in neighbors.items():
		nk = transfer(k, angle)

		if not inrange(nk, 0):
			continue

		new_neighbors[nk] = []

		for nei in n:
			nn = transfer(nei, angle)
			if inrange(nn, 0):
				new_neighbors[nk].append(nn)

	for k, vs in samplepoints.items():
		new_samplepoints[k] = []

		for v in vs:
			nv = transfer(v, angle)

			if inrange(nv, margin):
				new_samplepoints[k].append(nv)

	return sat_img, gt_seg, new_neighbors, new_samplepoints, mask


def neighbor_transpos(n_in):
	n_out = {}

	for k, v in n_in.items():
		n_out[(k[1], k[0])] = [(_v[1], _v[0]) for _v in v]

	return n_out


def neighbor_to_integer(n_in):
	n_out = {}

	for k, v in n_in.items():
		nk = (int(k[0]), int(k[1]))
		nv = n_out.get(nk, [])

		for _v in v:
			new_n_k = (int(_v[0]), int(_v[1]))

			if new_n_k not in nv:
				nv.append(new_n_k)

		n_out[nk] = nv

	return n_out


def draw_graph(prob, vector, neighbors, size, max_degree, r=1):
	"""Write node and edge targets for one tile (arrays are modified in place)."""

	def inside(p):
		return 0 <= p[0] < size and 0 <= p[1] < size

	for loc, n_locs in neighbors.items():
		if not inside(loc):
			continue

		# clamp the (2r+1) x (2r+1) patch so it stays inside the tile
		xs = slice(max(loc[0]-r, 0), min(loc[0]+r+1, size))
		ys = slice(max(loc[1]-r, 0), min(loc[1]+r+1, size))

		prob[xs, ys, 0] = 1
		prob[xs, ys, 1] = 0

		for n_loc in n_locs:
			if not inside(n_loc):
				continue

			d = math.atan2(n_loc[1] - loc[1], n_loc[0] - loc[0]) + math.pi
			j = int(d/(math.pi/3.0)) % max_degree

			prob[xs, ys, 2+2*j] = 1
			prob[xs, ys, 2+2*j+1] = 0

			vector[xs, ys, 2*j] = (n_loc[0] - loc[0]) / vector_norm
			vector[xs, ys, 2*j+1] = (n_loc[1] - loc[1]) / vector_norm


class Sat2GraphDataLoader():
	def __init__(self, folder, indrange=[0,10], imgsize=256, preload_tiles=4, max_degree=6, loadseg=False, random_mask=True, testing=False, dataset_image_size=2048, transpose=False):
		if imgsize > dataset_image_size:
			raise ValueError("imgsize cannot be larger than dataset_image_size")

		self.folder = folder
		self.indrange = indrange
		self.random_mask = random_mask
		self.dataset_image_size = dataset_image_size
		self.transpose = transpose

		self.preload_tiles = preload_tiles
		self.max_degree = max_degree
		self.num = 0
		self.loadseg = loadseg

		self.image_size = imgsize
		self.testing = testing
		global image_size
		image_size = imgsize

		# up to 256 px, shrinking to 0 when the tile is the same size as the crop
		self.margin = min(256, (dataset_image_size - imgsize) // 2)

		self.input_sat = np.zeros((8,imgsize,imgsize,3))
		self.gt_seg = np.zeros((8,imgsize,imgsize,1))
		self.target_prob = np.zeros((8,imgsize,imgsize,2*(max_degree + 1)))
		self.target_vector = np.zeros((8,imgsize,imgsize,2*max_degree))

		self.noise_mask = (np.random.rand(64,64,3) - 0.5) * 0.8

		random.seed(1)

	def _read_sat(self, ind):
		try:
			return imageio.imread(self.folder + "/region_%d_sat.png" % ind)
		except FileNotFoundError:
			return imageio.imread(self.folder + "/region_%d_sat.jpg" % ind)

	def _read_graph(self, ind):
		with open(self.folder + "/region_%d_refine_gt_graph.p" % ind, "rb") as f:
			neighbors = neighbor_to_integer(pickle.load(f))

		if self.transpose:
			neighbors = neighbor_transpos(neighbors)

		return neighbors

	def loadtile(self, ind):
		size = self.dataset_image_size

		sat_img = self._read_sat(ind).astype(np.float32)
		max_v = np.amax(sat_img) + 0.0001
		sat_img = (sat_img / max_v - 0.5) * 0.9
		sat_img = sat_img.reshape((1,size,size,3))

		tiles_prob = np.zeros((1, size, size, 2*(self.max_degree + 1)))
		tiles_vector = np.zeros((1, size, size, 2*self.max_degree))
		tiles_vector[:,:,:,1::2] = 1

		try:
			neighbors = self._read_graph(ind)
		except FileNotFoundError:
			neighbors = {}

		draw_graph(tiles_prob[0], tiles_vector[0], neighbors, size, self.max_degree)

		return sat_img, tiles_prob, tiles_vector

	# num is unused
	def preload(self, num=1024, seg_only=False):
		self.noise_mask = np.random.rand(64,64,3) * 1.0 + 0.5

		n = self.preload_tiles
		size = self.dataset_image_size

		self.tiles_input = np.zeros((n, size, size, 3))
		self.tiles_gt_seg = np.zeros((n, size, size, 1))
		self.tiles_prob = np.zeros((n, size, size, 2*(self.max_degree + 1)))
		self.tiles_vector = np.zeros((n, size, size, 2*self.max_degree))
		self.tiles_prob[:,:,:,1::2] = 1
		self.rotmask = np.ones((n, size, size))
		self.samplepoints = []

		for i in range(n):
			ind = random.choice(self.indrange)

			with open(self.folder + "/region_%d_refine_gt_graph_samplepoints.json" % ind, "r") as f:
				samplepoints = json.load(f)

			sat_img = self._read_sat(ind)
			max_v = np.amax(sat_img) + 0.0001
			neighbors = self._read_graph(ind)
			gt_seg = imageio.imread(self.folder + "/region_%d_gt.png" % ind)

			# random rotation augmentation
			if not self.testing and random.randint(0,5) < 4:
				angle = random.randint(0,3) * 90 + random.randint(-30,30)
				sat_img, gt_seg, neighbors, samplepoints, rotmask = rotate(sat_img, gt_seg, neighbors, samplepoints, angle=angle, size=size, margin=self.margin)
				self.rotmask[i,:,:] = rotmask

			# appended after rotation so the crops match the rotated image
			self.samplepoints.append(samplepoints)

			self.tiles_input[i,:,:,:] = sat_img.astype(np.float32) / max_v - 0.5
			self.tiles_gt_seg[i,:,:,0] = gt_seg.astype(np.float32) / 255.0 - 0.5

			draw_graph(self.tiles_prob[i], self.tiles_vector[i], neighbors, size, self.max_degree)

			if not self.testing:
				self.tiles_input[i] = self.tiles_input[i] * (0.8 + 0.2 * random.random()) - (random.random() * 0.4 - 0.2)
				self.tiles_input[i] = np.clip(self.tiles_input[i], -0.5, 0.5)

				for c in range(3):
					self.tiles_input[i,:,:,c] *= 0.8 + 0.2 * random.random()

	def getBatch(self, batchsize=64, st=0):
		image_size = self.image_size

		low = self.margin
		high = self.dataset_image_size - self.margin - image_size

		for i in range(batchsize):
			c = 0
			while True:
				tile_id = random.randint(0, self.preload_tiles-1)
				coin = random.randint(0,99)

				if coin < 20: # random crop
					# bounded, so a blank rotated corner cannot cause an endless loop
					for attempt in range(100):
						x = random.randint(low, high)
						y = random.randint(low, high)

						if self.rotmask[tile_id,x,y] > 0.5:
							break
				else:
					if coin < 40:
						key = 'complicated_intersections'
					elif coin < 60:
						key = 'parallel_road'
					else:
						key = 'overpass'

					sps = self.samplepoints[tile_id][key]

					if len(sps) == 0 and c < 10:
						c += 1
						continue

					if len(sps) == 0:
						x, y = low, low
					else:
						sp = random.choice(sps)
						x = np.clip(sp[0] - image_size/2, low, high)
						y = np.clip(sp[1] - image_size/2, low, high)

				x = int(x)
				y = int(y)

				c += 1
				if np.sum(self.tiles_gt_seg[tile_id, x:x+image_size, y:y+image_size, :] + 0.5) < 20*20 and c < 10:
					continue

				self.input_sat[i] = self.tiles_input[tile_id, x:x+image_size, y:y+image_size, :]

				if random.randint(0,100) < 50 and self.random_mask:
					# add noise
					for it in range(random.randint(1,5)):
						xx = random.randint(0, image_size-64-1)
						yy = random.randint(0, image_size-64-1)

						self.input_sat[i,xx:xx+64,yy:yy+64,:] = np.multiply(self.input_sat[i,xx:xx+64,yy:yy+64,:] + 0.5, self.noise_mask) - 0.5

					# add more noise
					for it in range(random.randint(1,3)):
						xx = random.randint(0, image_size-64-1)
						yy = random.randint(0, image_size-64-1)

						self.input_sat[i,xx:xx+64,yy:yy+64,:] = self.noise_mask - 1.0

				self.target_prob[i] = self.tiles_prob[tile_id, x:x+image_size, y:y+image_size, :]
				self.target_vector[i] = self.tiles_vector[tile_id, x:x+image_size, y:y+image_size, :]
				self.gt_seg[i] = self.tiles_gt_seg[tile_id, x:x+image_size, y:y+image_size, :]
				break

		return self.input_sat[st:st+batchsize], self.target_prob[st:st+batchsize], self.target_vector[st:st+batchsize], self.gt_seg[st:st+batchsize]
