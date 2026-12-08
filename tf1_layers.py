"""Drop-in replacements for the TF1 layers the Sat2Graph checkpoint was saved with.

They build variables with get_variable/variable_scope so the names match the
original checkpoint exactly (tf.contrib batch_norm / tf.layers.conv2d naming),
and they work with Keras 3 / TF >= 2.16 (no keras layers, no tf.layers).
"""
import tensorflow as tf

v1 = tf.compat.v1

# tf_contrib.layers.variance_scaling_initializer() == He normal (scale 2, fan_in, truncated normal)
conv_init = tf.keras.initializers.VarianceScaling(scale=2.0, mode="fan_in", distribution="truncated_normal")
# tf_contrib.layers.l2_regularizer(s) == s * tf.nn.l2_loss(w) == (s/2) * sum(w^2)
conv_reg = tf.keras.regularizers.L2(l2=0.0001 / 2.0)


def batch_norm(x, is_training, scope=None, decay=0.99, epsilon=1e-3):
    """Same variables as tf.contrib.layers.batch_norm(..., updates_collections=None, fused=False):
    <scope>/{beta,gamma,moving_mean,moving_variance}. scope=None -> 'BatchNorm', 'BatchNorm_1', ..."""
    with v1.variable_scope(scope, default_name="BatchNorm"):
        c = x.shape.as_list()[-1]
        beta = v1.get_variable("beta", [c], initializer=tf.keras.initializers.Zeros(), trainable=True)
        gamma = v1.get_variable("gamma", [c], initializer=tf.keras.initializers.Ones(), trainable=True)
        moving_mean = v1.get_variable("moving_mean", [c], initializer=tf.keras.initializers.Zeros(), trainable=False)
        moving_var = v1.get_variable("moving_variance", [c], initializer=tf.keras.initializers.Ones(), trainable=False)

        def train_branch():
            mean, var = tf.nn.moments(x, axes=[0, 1, 2])
            up_m = v1.assign(moving_mean, moving_mean * decay + mean * (1.0 - decay))
            up_v = v1.assign(moving_var, moving_var * decay + var * (1.0 - decay))
            with tf.control_dependencies([up_m, up_v]):
                return tf.nn.batch_normalization(x, tf.identity(mean), tf.identity(var), beta, gamma, epsilon)

        def test_branch():
            return tf.nn.batch_normalization(x, moving_mean, moving_var, beta, gamma, epsilon)

        out = tf.cond(tf.convert_to_tensor(is_training), train_branch, test_branch)
        out.set_shape(x.shape)
        return out


def conv2d(x, channels, kernel, stride, padding="SAME", use_bias=True, scope="conv_0"):
    """Same variables as tf.layers.conv2d inside variable_scope(scope): <scope>/conv2d/{kernel,bias}."""
    with v1.variable_scope(scope):
        with v1.variable_scope("conv2d"):
            in_ch = x.shape.as_list()[-1]
            w = v1.get_variable("kernel", [kernel, kernel, in_ch, channels], initializer=conv_init, regularizer=conv_reg)
            y = tf.nn.conv2d(x, w, [1, stride, stride, 1], padding=padding.upper())
            if use_bias:
                b = v1.get_variable("bias", [channels], initializer=tf.keras.initializers.Zeros())
                y = tf.nn.bias_add(y, b)
            return y