import tensorflow as tf
from .AMSGrad import AMSGrad

class Trainer:
    def __init__(self, learning_rate=1e-3, decay_steps=100000, decay_rate=0.96, scope=None):
        self._scope = scope

        with tf.compat.v1.variable_scope(self.scope):
            # Global step (resource variable in TF2-compat)
            self._global_step = tf.Variable(0, name='global_step', trainable=False)

            # Learning rate schedule
            self._learning_rate = tf.compat.v1.train.exponential_decay(
                learning_rate, self._global_step, decay_steps, decay_rate
            )

            # Optimizer (AMSGrad in TF1-compat mode)
            self._optimizer = AMSGrad(learning_rate=self._learning_rate)

        # Will be set in build_train_op
        self._ema = None
        self._model_vars = None
        self._backup_vars = None

    def build_train_op(self, loss, moving_avg_decay=0.999, max_norm=10.0, dependencies=None):
        if dependencies is None:
            dependencies = []

        # Compute and clip gradients
        gradients_vars = self._optimizer.compute_gradients(loss)
        gradients, variables = zip(*gradients_vars)
        summary_op = tf.compat.v1.summary.scalar("global_gradient_norm", tf.linalg.global_norm(gradients))
        clipped_gradients, _ = tf.clip_by_global_norm(gradients, max_norm)
        apply_gradient_op = self._optimizer.apply_gradients(
            list(zip(clipped_gradients, variables)), global_step=self._global_step
        )

        # Model variable collection
        self._model_vars = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES)

        # Exponential Moving Average
        self._ema = tf.train.ExponentialMovingAverage(moving_avg_decay, self._global_step)
        ema_op = self._ema.apply(self._model_vars)

        # Create backup variables WITHOUT reading live values at build time
        with tf.compat.v1.variable_scope('backup_variables'):
            self._backup_vars = [
                tf.compat.v1.get_variable(
                    name="backup_" + var.op.name.replace(":", "_"),
                    dtype=var.dtype.base_dtype,
                    trainable=False,
                    initializer=var.initial_value  # safe initializer, no runtime read
                )
                for var in self._model_vars
            ]

        # Gather update ops (e.g., BatchNorm)
        update_ops = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.UPDATE_OPS)

        # Final train op: run gradients, summaries, EMA, and updates
        with tf.control_dependencies([apply_gradient_op, summary_op, ema_op] + update_ops + dependencies):
            train_op = tf.no_op(name='train')

        return train_op

    def load_averaged_variables(self):
        # Assign EMA averages into the model vars (no .read_value needed)
        return tf.group(*(
            tf.compat.v1.assign(var, self._ema.average(var))
            for var in self._model_vars
        ))

    def save_variable_backups(self):
        # Copy current model var values into backups at runtime
        return tf.group(*(
            tf.compat.v1.assign(bck, var.read_value())
            for var, bck in zip(self._model_vars, self._backup_vars)
        ))

    def restore_variable_backups(self):
        # Restore model vars from backups
        return tf.group(*(
            tf.compat.v1.assign(var, bck.read_value())
            for var, bck in zip(self._model_vars, self._backup_vars)
        ))

    @property
    def scope(self):
        return self._scope

    @property
    def global_step(self):
        return self._global_step

    @property
    def ema(self):
        return self._ema

    @property
    def model_vars(self):
        return self._model_vars

    @property
    def backup_vars(self):
        return self._backup_vars
