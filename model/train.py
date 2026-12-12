"""Train, validate or test Sat2Graph on the 20-city dataset.

Train:  python train.py -model_save tmp -instance_id test
Test:   python train.py -model_save tmp -instance_id test -mode test -model_recover <path>
"""
import argparse
import os
import random
import sys
from datetime import datetime
from time import time

import numpy as np
import tensorflow as tf
from PIL import Image

from decoder import DecodeAndVis
from model import Sat2GraphModel
from dataloader import Sat2GraphDataLoader

parser = argparse.ArgumentParser()
parser.add_argument('-model_save', type=str, required=True, help='model save folder')
parser.add_argument('-instance_id', type=str, required=True)
parser.add_argument('-model_recover', type=str, default=None, help='weights to restore')
parser.add_argument('-image_size', type=int, default=256, help='crop size')
parser.add_argument('-tile_size', type=int, default=256, help='size of the source images')
parser.add_argument('-lr', type=float, default=0.001)
parser.add_argument('-lr_decay', type=float, default=0.5)
parser.add_argument('-lr_decay_step', type=int, default=50000)
parser.add_argument('-init_step', type=int, default=0)
parser.add_argument('-resnet_step', type=int, default=8)
parser.add_argument('-channel', type=int, default=12)
parser.add_argument('-mode', type=str, default="train", choices=["train", "test", "validate"])
parser.add_argument('-test_ids', nargs='+', type=int, default=[])
parser.add_argument('-n_imgs', type=int, default=180)
parser.add_argument('-split', action='store_true', help='random 80/10/10 split')
parser.add_argument('-preload_tiles', type=int, default=64, help='training tiles held in memory')
parser.add_argument('-reload_step', type=int, default=400, help='steps between reloads')
parser.add_argument('-batch_size', type=int, default=2, help='batch size')
parser.add_argument('-max_steps', type=int, default=300_002, help='maximum number of training steps')
args = parser.parse_args()
print(args)

image_size = args.image_size
tile_size = args.tile_size
assert image_size % 32 == 0, "image size must be a multiple of 32"
assert tile_size % 32 == 0, "tile size must be a multiple of 32"
assert tile_size >= image_size, "tile size must be >= image size"

osmdataset = "../data/20cities/"
log_folder = "alllogs"
max_degree = 6
channels = 2 + 4*max_degree + 2
batch_size = args.batch_size if args.mode == "train" else 1

instance_id = "%s_%d_%d__channel%d" % (args.instance_id, image_size, args.resnet_step, args.channel)
run = "run-" + datetime.today().strftime('%Y-%m-%d-%H-%M-%S') + "-" + instance_id
validation_folder = "validation_" + instance_id
model_save_folder = args.model_save + instance_id + "/"
os.makedirs(validation_folder, exist_ok=True)
os.makedirs(model_save_folder, exist_ok=True)


def split_dataset():
	if args.split:
		ids = list(range(args.n_imgs))
		# fixed seed so that train and test runs get the same split
		random.Random(0).shuffle(ids)
		a, b = int(0.8*len(ids)), int(0.9*len(ids))
		train, test, val = ids[:a], ids[a:b], ids[b:]
	else:
		ids = range(args.n_imgs)
		train = [x for x in ids if x % 10 < 8]
		test = [x for x in ids if x % 10 == 9 or x % 20 == 8]
		val = [x for x in ids if x % 20 == 18]

	if args.test_ids and args.mode == "test":
		test = args.test_ids

	print("training set", len(train))
	print("testing set", len(test))
	print("validation set", len(val))
	return train, test, val


def predict_tiles(model, tiles):
	loader = Sat2GraphDataLoader(osmdataset, [], imgsize=image_size, preload_tiles=1,
		random_mask=False, testing=True, dataset_image_size=tile_size)

	raw_folder = "rawoutputs_%s" % args.instance_id
	os.makedirs(raw_folder, exist_ok=True)
	os.makedirs("outputs", exist_ok=True)

	# no padding needed when the tile is exactly one window
	pad = 32 if tile_size > image_size else 0
	padding = ((0,0), (pad,pad), (pad,pad), (0,0))
	full = tile_size + 2*pad
	last = full - image_size
	positions = sorted(set(range(0, last+1, image_size//4)) | {last})

	# trust the centre of each window more than its border
	weights = np.ones((image_size, image_size, channels)) * 0.001
	for border, w in ((32, 0.5), (56, 1.0), (88, 1.5)):
		weights[border:image_size-border, border:image_size-border, :] = w

	gt_seg = np.zeros((1, image_size, image_size, 1))

	for tile_id in tiles:
		t0 = time()
		input_sat, gt_prob, gt_vector = loader.loadtile(tile_id)
		sat_p = np.pad(input_sat, padding, 'constant')
		prob_p = np.pad(gt_prob, padding, 'constant')
		vec_p = np.pad(gt_vector, padding, 'constant')

		output = np.zeros((full, full, channels))
		mask = np.zeros((full, full, channels))

		for x in positions:
			for y in positions:
				win = (slice(None), slice(x, x+image_size), slice(y, y+image_size))
				_output = model.Evaluate(sat_p[win], prob_p[win], vec_p[win], gt_seg)[1]
				output[x:x+image_size, y:y+image_size] += _output[0] * weights
				mask[x:x+image_size, y:y+image_size] += weights

		output = (output / mask)[pad:pad+tile_size, pad:pad+tile_size]

		prefix = "outputs/region_%d" % tile_id
		Image.fromarray((output[:,:,0] * 255).astype(np.uint8)).save(prefix + "_output_keypoints.png")
		Image.fromarray(((input_sat[0] + 0.5) * 255).astype(np.uint8)).save(prefix + "_input.png")
		DecodeAndVis(output, prefix + "_output", thr=0.05, edge_thr=0.05, snap=True, imagesize=tile_size)
		np.save("%s/region_%d_output_raw" % (raw_folder, tile_id), output)
		print("tile %d done in %.2f seconds" % (tile_id, time() - t0))


def save_validation_images(index, input_sat, gt_seg, output):
	prefix = "%s/tile%d_" % (validation_folder, index)

	def save(array, name):
		Image.fromarray(array.astype(np.uint8)).save(prefix + name + ".png")

	save((input_sat + 0.5) * 255.0, "input_sat")
	save((gt_seg[:,:,0] + 0.5) * 255.0, "gt_seg")
	save(output[:,:,-2] * 255.0, "output_seg")
	save(output[:,:,0] * 255.0, "output_keypoints")
	DecodeAndVis(output[:,:,0:2 + 4*max_degree], prefix + "output_graph_0.01_snap.png",
		thr=0.01, snap=True, imagesize=image_size)


def train(model, indrange_train, indrange_validation):
	loader_train = Sat2GraphDataLoader(osmdataset, indrange_train, imgsize=image_size,
		preload_tiles=args.preload_tiles, testing=False, random_mask=True,
		dataset_image_size=tile_size)
	loader_train.preload()

	loader_val = Sat2GraphDataLoader(osmdataset, indrange_validation, imgsize=image_size,
		preload_tiles=len(indrange_validation), random_mask=False, testing=True,
		dataset_image_size=tile_size)
	loader_val.preload()

	# copy, because getBatch reuses its arrays
	validation_data = []
	for j in range(32 // batch_size):
		validation_data.append([np.copy(a) for a in loader_val.getBatch(batch_size)])

	step = args.init_step
	lr = args.lr
	sums = np.zeros(4)  # loss, prob, vector, seg
	test_loss = 0
	t_load, t_train, t_last = 0, 0, time()

	while True:
		t0 = time()
		input_sat, gt_prob, gt_vector, gt_seg = loader_train.getBatch(batch_size)
		t_load += time() - t0

		t0 = time()
		loss, grad_max, prob_loss, vector_loss, seg_loss, _ = model.Train(input_sat, gt_prob, gt_vector, gt_seg, lr)
		sums += [loss, prob_loss, vector_loss, seg_loss]

		if step < 1 and args.model_recover is not None:
			model.restoreModel(args.model_recover)
            print("Model restored successfully from", args.model_recover)

		t_train += time() - t0

		if step % 10 == 0:
			done = (step % 200) // 10
			sys.stdout.write("\rbatch:%d " % step + ">>" * done + "--" * (20 - done))
			sys.stdout.flush()

		if step % 200 == 0:
			if step % 1000 == 0 or step < 1000:
				test_loss = 0
				save_images = step < 1000 or step == 1000 or step % 2000 == 0

				for j, (sat, prob, vector, seg) in enumerate(validation_data):
					_test_loss, output = model.Evaluate(sat, prob, vector, seg)
					test_loss += _test_loss

					if save_images:
						for k in range(batch_size):
							save_validation_images(j*batch_size + k, sat[k], seg[k], output[k])

				test_loss /= len(validation_data)

			avg = sums / 200.0
			print("")
			print("step", step, "loss", avg[0], "test_loss", test_loss, "prob_loss", avg[1],
				"vector_loss", avg[2], "seg_loss", avg[3])
			sums[:] = 0

		if step > 0 and step % args.reload_step == 0:
			t0 = time()
			loader_train.preload()
			t_load += time() - t0

		if step > 0 and step % 2000 == 0:
			print(time() - t_last, t_load, t_train)
			t_load, t_train, t_last = 0, 0, time()

		if step > 0 and step % 10000 == 0:
			model.saveModel(model_save_folder + "model%d" % step)

		if step > 0 and step % args.lr_decay_step == 0:
			lr *= args.lr_decay

		step += 1
		if step == args.max_steps:
			break


gpu_options = tf.compat.v1.GPUOptions(per_process_gpu_memory_fraction=0.95)
with tf.compat.v1.Session(config=tf.compat.v1.ConfigProto(gpu_options=gpu_options)) as sess:
	model = Sat2GraphModel(sess, image_size=image_size, resnet_step=args.resnet_step, 
                        batchsize=batch_size, channel=args.channel, mode=args.mode)

	if args.model_recover is not None:
		print("model recover", args.model_recover)
		try:
			model.restoreModel(args.model_recover)
			print("Model restored successfully from", args.model_recover)
		except Exception as e:
			sys.exit("Error restoring model: %s" % e)

	writer = tf.compat.v1.summary.FileWriter(log_folder + "/" + run, sess.graph)

	indrange_train, indrange_test, indrange_validation = split_dataset()

	if args.mode == "train":
		train(model, indrange_train, indrange_validation)
	else:
		tiles = indrange_validation if args.mode == "validate" else indrange_test
		predict_tiles(model, tiles)