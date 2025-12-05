# AMSGrad for TensorFlow 2.x (TF1-compat mode)
# Minimal changes to preserve legacy semantics and syntax while running under TF2.

import tensorflow as tf

# Force TF1-style graph mode to keep legacy optimizer behavior
tf.compat.v1.disable_eager_execution()

class AMSGrad(tf.compat.v1.train.Optimizer):
    def __init__(self, learning_rate=0.01, beta1=0.9, beta2=0.99, epsilon=1e-8, use_locking=False, name="AMSGrad"):
        super(AMSGrad, self).__init__(use_locking, name)
        self._lr = learning_rate
        self._beta1 = beta1
        self._beta2 = beta2
        self._epsilon = epsilon

        self._lr_t = None
        self._beta1_t = None
        self._beta2_t = None
        self._epsilon_t = None

        self._beta1_power = None
        self._beta2_power = None

    def _create_slots(self, var_list):
        first_var = min(var_list, key=lambda x: x.name)

        create_new = self._beta1_power is None
        # In TF1-compat graph mode, if powers belong to a different graph, recreate them
        if not create_new and not tf.executing_eagerly():
            create_new = (self._beta1_power.graph is not first_var.graph)

        if create_new:
            # Replace explicit colocation with device placement
            with tf.device(first_var.device):
                self._beta1_power = tf.compat.v1.get_variable(
                    "beta1_power", initializer=self._beta1, trainable=False
                )
                self._beta2_power = tf.compat.v1.get_variable(
                    "beta2_power", initializer=self._beta2, trainable=False
                )

        # Create slots for the first and second moments.
        for v in var_list:
            self._zeros_slot(v, "m", self._name)
            self._zeros_slot(v, "v", self._name)
            self._zeros_slot(v, "vhat", self._name)

    def _prepare(self):
        self._lr_t      = tf.convert_to_tensor(self._lr)
        self._beta1_t   = tf.convert_to_tensor(self._beta1)
        self._beta2_t   = tf.convert_to_tensor(self._beta2)
        self._epsilon_t = tf.convert_to_tensor(self._epsilon)

    def _apply_dense(self, grad, var):
        # Ensure gradient dtype matches variable dtype
        if grad.dtype.base_dtype != var.dtype.base_dtype:
            grad = tf.cast(grad, var.dtype.base_dtype)

        beta1_power = tf.cast(self._beta1_power, var.dtype.base_dtype)
        beta2_power = tf.cast(self._beta2_power, var.dtype.base_dtype)
        lr_t        = tf.cast(self._lr_t,        var.dtype.base_dtype)
        beta1_t     = tf.cast(self._beta1_t,     var.dtype.base_dtype)
        beta2_t     = tf.cast(self._beta2_t,     var.dtype.base_dtype)
        epsilon_t   = tf.cast(self._epsilon_t,   var.dtype.base_dtype)

        lr = lr_t * tf.sqrt(1.0 - beta2_power) / (1.0 - beta1_power)

        # Slot variables (use read_value() for math)
        m    = self.get_slot(var, "m")
        v    = self.get_slot(var, "v")
        vhat = self.get_slot(var, "vhat")

        # m_t = beta1 * m + (1 - beta1) * g
        m_scaled_g_values = grad * (1.0 - beta1_t)
        m_t = tf.compat.v1.assign(
            m, beta1_t * m.read_value() + m_scaled_g_values,
            use_locking=self._use_locking
        )

        # v_t = beta2 * v + (1 - beta2) * (g * g)
        v_scaled_g_values = tf.square(grad) * (1.0 - beta2_t)
        v_t = tf.compat.v1.assign(
            v, beta2_t * v.read_value() + v_scaled_g_values,
            use_locking=self._use_locking
        )

        # AMSGrad: vhat = max(vhat, v_t)
        vhat_t = tf.compat.v1.assign(
            vhat, tf.maximum(vhat.read_value(), v_t),
            use_locking=self._use_locking
        )
        v_sqrt = tf.sqrt(vhat_t)

        var_update = tf.compat.v1.assign_sub(
            var, lr * m_t / (v_sqrt + epsilon_t),
            use_locking=self._use_locking
        )
        return tf.group(var_update, m_t, v_t, vhat_t)

    def _resource_apply_dense(self, grad, var):
        # Ensure gradient dtype matches variable dtype
        if grad.dtype.base_dtype != var.dtype.base_dtype:
            grad = tf.cast(grad, var.dtype.base_dtype)

        beta1_power = tf.cast(self._beta1_power, grad.dtype.base_dtype)
        beta2_power = tf.cast(self._beta2_power, grad.dtype.base_dtype)
        lr_t        = tf.cast(self._lr_t,        grad.dtype.base_dtype)
        beta1_t     = tf.cast(self._beta1_t,     grad.dtype.base_dtype)
        beta2_t     = tf.cast(self._beta2_t,     grad.dtype.base_dtype)
        epsilon_t   = tf.cast(self._epsilon_t,   grad.dtype.base_dtype)

        lr = lr_t * tf.sqrt(1.0 - beta2_power) / (1.0 - beta1_power)

        # Slot variables (ResourceVariables). Use read_value() for RHS math.
        m    = self.get_slot(var, "m")
        v    = self.get_slot(var, "v")
        vhat = self.get_slot(var, "vhat")

        m_scaled_g_values = grad * (1.0 - beta1_t)
        m_t = tf.compat.v1.assign(
            m, beta1_t * m.read_value() + m_scaled_g_values,
            use_locking=self._use_locking
        )

        v_scaled_g_values = tf.square(grad) * (1.0 - beta2_t)
        v_t = tf.compat.v1.assign(
            v, beta2_t * v.read_value() + v_scaled_g_values,
            use_locking=self._use_locking
        )

        vhat_t = tf.compat.v1.assign(
            vhat, tf.maximum(vhat.read_value(), v_t),
            use_locking=self._use_locking
        )

        denom = tf.sqrt(vhat_t) + epsilon_t
        var_update = tf.compat.v1.assign_sub(
            var, lr * m_t / denom,
            use_locking=self._use_locking
        )
        return tf.group(var_update, m_t, v_t, vhat_t)

    def _apply_sparse_shared(self, grad, var, indices, scatter_add):
        beta1_power = tf.cast(self._beta1_power, var.dtype.base_dtype)
        beta2_power = tf.cast(self._beta2_power, var.dtype.base_dtype)
        lr_t        = tf.cast(self._lr_t,        var.dtype.base_dtype)
        beta1_t     = tf.cast(self._beta1_t,     var.dtype.base_dtype)
        beta2_t     = tf.cast(self._beta2_t,     var.dtype.base_dtype)
        epsilon_t   = tf.cast(self._epsilon_t,   var.dtype.base_dtype)

        lr = lr_t * tf.sqrt(1.0 - beta2_power) / (1.0 - beta1_power)

        m = self.get_slot(var, "m")
        v = self.get_slot(var, "v")
        vhat = self.get_slot(var, "vhat")

        # m_t = beta1 * m + (1 - beta1) * g (sparse)
        m_scaled_g_values = grad * (1.0 - beta1_t)
        m_t = tf.compat.v1.assign(m, m.read_value() * beta1_t, use_locking=self._use_locking)
        with tf.control_dependencies([m_t]):
            m_t = scatter_add(m, indices, m_scaled_g_values)

        # v_t = beta2 * v + (1 - beta2) * (g * g) (sparse)
        v_scaled_g_values = tf.square(grad) * (1.0 - beta2_t)
        v_t = tf.compat.v1.assign(v, v.read_value() * beta2_t, use_locking=self._use_locking)
        with tf.control_dependencies([v_t]):
            v_t = scatter_add(v, indices, v_scaled_g_values)

        # AMSGrad: vhat = max(vhat, v_t)
        vhat_t = tf.compat.v1.assign(vhat, tf.maximum(vhat.read_value(), v_t), use_locking=self._use_locking)
        v_sqrt = tf.sqrt(vhat_t)

        var_update = tf.compat.v1.assign_sub(
            var, lr * m_t / (v_sqrt + epsilon_t),
            use_locking=self._use_locking
        )
        return tf.group(var_update, m_t, v_t, vhat_t)

    def _apply_sparse(self, grad, var):
        return self._apply_sparse_shared(
            grad.values, var, grad.indices,
            lambda x, i, v: tf.compat.v1.scatter_add(x, i, v, use_locking=self._use_locking)
        )

    def _resource_scatter_add(self, x, i, v):
        # Resource scatter add using TF2 raw op; return updated value tensor
        with tf.control_dependencies(
            [tf.raw_ops.ResourceScatterAdd(resource=x.handle, indices=i, updates=v)]
        ):
            return x.value()

    def _resource_apply_sparse(self, grad, var, indices):
        return self._apply_sparse_shared(grad, var, indices, self._resource_scatter_add)

    def _finish(self, update_ops, name_scope):
        # Update the power accumulators.
        with tf.control_dependencies(update_ops):
            # Place updates on the same device as the power variables
            with tf.device(self._beta1_power.device):
                update_beta1 = tf.compat.v1.assign(
                    self._beta1_power,
                    self._beta1_power * self._beta1_t,
                    use_locking=self._use_locking
                )
                update_beta2 = tf.compat.v1.assign(
                    self._beta2_power,
                    self._beta2_power * self._beta2_t,
                    use_locking=self._use_locking
                )
        return tf.group(*(update_ops + [update_beta1, update_beta2]), name=name_scope)
