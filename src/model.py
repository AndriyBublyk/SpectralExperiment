"""
Minimal Vanilla RNN model. Written by Andriy Bublyk (@AndriyBublyk)
"""


import numpy as np


def scaler(W, target_rho):
    """
    Scales matrix so that its spectral radius equals to rho
    """
    
    eigs = np.linalg.eigvals(W)
    rho = np.max(np.abs(eigs))
    if rho == 0:
        return W
    
    return (target_rho / rho) * W


class MyRnN:
    def __init__(self, input_size, hidden_size, 
                 output_size=1, learning_rate=0.0, dtype=np.float64):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.dtype = dtype
        self.W_xh = (np.random.randn(hidden_size, input_size) * 0.01).astype(dtype)
        self.W_hh = (np.random.randn(hidden_size, hidden_size) * 0.01).astype(dtype)
        self.W_hy = (np.random.randn(output_size, hidden_size) * 0.01).astype(dtype)
        self.b_h = np.zeros((hidden_size, 1), dtype=dtype)
        self.b_y = np.zeros((output_size, 1), dtype=dtype)

        self.h0 = np.zeros((hidden_size, 1), dtype=dtype)

    def W_hhMatrix(self, W):
        assert W.shape == (self.hidden_size, self.hidden_size)
        self.W_hh = W.astype(self.dtype)

    def forward(self, x_seq, h_init=None):
        """
        Just a forward pass
        """
        
        if h_init is None:
            h = self.h0.copy()
        else:
            h = h_init.copy()
            
        h_outputs = []
        y_outputs = []
        
        for x_t in x_seq:
            a = self.W_xh @ x_t + self.W_hh @ h + self.b_h 
            h = np.tanh(a)
            y = self.W_hy @ h + self.b_y
            h_outputs.append(h.copy())
            y_outputs.append(y.copy())
            
        return h_outputs, y_outputs

    def loss_last(self, y_outputs, y_true_seq):
        y_pred_last = y_outputs[-1]
        y_true_last = y_true_seq[-1]
        
        return float(np.mean((y_pred_last - y_true_last) ** 2))
    
    def _clip_grads(self, grads, max_norm=1.0):
        for key, grad in grads.items():
            if isinstance(grad, np.ndarray):
                np.clip(grad, -max_norm, max_norm, out=grad)
                print(f"[CLIP] {key} max abs value after clip: {np.max(np.abs(grad)):.6f}")
                 
        return grads

    def no_update(self, x_seq, y_true_seq, h_init=None):
        """
        Computes gradients without updating weights
        """
        
        T = len(x_seq)
        h_outputs, y_outputs = self.forward(x_seq, h_init=h_init)

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        dL_dh_post_next = np.zeros((self.hidden_size, 1), dtype=self.dtype)

        grad_post_norms = [] 
        grad_input_norms = [] 


        for t in reversed(range(T)):
            y_t = y_outputs[t]
            h_t = h_outputs[t]
            x_t = x_seq[t]
            y_true_t = y_true_seq[t]

        
            dL_dy_t = 2.0 * (y_t - y_true_t)
            dW_hy += dL_dy_t @ h_t.T
            db_y += dL_dy_t
            dL_dh_post = self.W_hy.T @ dL_dy_t + dL_dh_post_next
            grad_post_norms.append(float(np.linalg.norm(dL_dh_post)))
            dL_da_t = dL_dh_post * (1.0 - h_t ** 2)
            dL_dx_t = self.W_xh.T @ dL_da_t
            grad_input_norms.append(float(np.linalg.norm(dL_dx_t)))

            dW_xh += dL_da_t @ x_t.T
            
            if t > 0:
                dW_hh += dL_da_t @ h_outputs[t - 1].T
            db_h += dL_da_t

            dL_dh_post_next = self.W_hh.T @ dL_da_t

        grad_post_norms = grad_post_norms[::-1]
        grad_input_norms = grad_input_norms[::-1]

        grads = {
            "dW_xh": dW_xh,
            "dW_hh": dW_hh,
            "dW_hy": dW_hy,
            "db_h": db_h,
            "db_y": db_y
        }
        
        self._clip_grads(grads, max_norm=1.0)  
        
        return grad_post_norms, grad_input_norms, grads 

    def backward(self, x_seq, y_true_seq):
        """
        Computes gradients and applies a gradient step
        """
        
        grad_post_norms, grad_input_norms, grads = self.no_update(x_seq, y_true_seq)
        if self.learning_rate > 0:
            self.W_xh -= self.learning_rate * grads["dW_xh"]
            self.W_hh -= self.learning_rate * grads["dW_hh"]
            self.W_hy -= self.learning_rate * grads["dW_hy"]
            self.b_h -= self.learning_rate * grads["db_h"]
            self.b_y -= self.learning_rate * grads["db_y"]
            
        return grad_post_norms, grad_input_norms, grads
     