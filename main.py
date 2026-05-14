import numpy as np
import pickle
import os


def load_mnist_npz(filepath):
    with np.load(filepath) as data:
        X_train = data['x_train'].reshape(len(data['x_train']), 784)
        Y_train = data['y_train']
        X_test = data['x_test'].reshape(len(data['x_test']), 784)
        Y_test = data['y_test']
    return X_train, Y_train, X_test, Y_test

def normalize(X):
    return X / 255.0

def one_hot_encode(Y, num_classes=10):
    one_hot = np.zeros((Y.size, num_classes))
    one_hot[np.arange(Y.size), Y] = 1
    return one_hot


class MLP:
    def __init__(self, input_size=784, hidden1=64, hidden2=32, output_size=10, learning_rate=0.1):
        self.lr = learning_rate
        self.W1 = np.random.randn(hidden1, input_size) * np.sqrt(2. / input_size)
        self.b1 = np.zeros((hidden1, 1))
        self.W2 = np.random.randn(hidden2, hidden1) * np.sqrt(2. / hidden1)
        self.b2 = np.zeros((hidden2, 1))
        self.W3 = np.random.randn(output_size, hidden2) * np.sqrt(2. / hidden2)
        self.b3 = np.zeros((output_size, 1))

    def relu(self, Z):
        return np.maximum(0, Z)

    def relu_derivative(self, Z):
        return Z > 0

    def softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
        return expZ / np.sum(expZ, axis=0, keepdims=True)

    def forward(self, X):
        self.Z1 = np.dot(self.W1, X) + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = np.dot(self.W2, self.A1) + self.b2
        self.A2 = self.relu(self.Z2)
        self.Z3 = np.dot(self.W3, self.A2) + self.b3
        self.A3 = self.softmax(self.Z3)
        return self.A3

    def compute_loss(self, Y_hat, Y):
        m = Y.shape[1]
        loss = -np.sum(Y * np.log(Y_hat + 1e-8)) / m
        return loss

    def backward(self, X, Y):
        m = X.shape[1]
        
        dZ3 = self.A3 - Y
        dW3 = np.dot(dZ3, self.A2.T) / m
        db3 = np.sum(dZ3, axis=1, keepdims=True) / m

        dZ2 = np.dot(self.W3.T, dZ3) * self.relu_derivative(self.Z2)
        dW2 = np.dot(dZ2, self.A1.T) / m
        db2 = np.sum(dZ2, axis=1, keepdims=True) / m

        dZ1 = np.dot(self.W2.T, dZ2) * self.relu_derivative(self.Z1)
        dW1 = np.dot(dZ1, X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3

    def train(self, X, Y, epochs=100, batch_size=64):
        Y_onehot = one_hot_encode(Y).T
        m = X.shape[1]
        
        for epoch in range(epochs):
            permutation = np.random.permutation(m)
            X_shuffled = X[:, permutation]
            Y_shuffled = Y_onehot[:, permutation]

            for i in range(0, m, batch_size):
                X_batch = X_shuffled[:, i:i+batch_size]
                Y_batch = Y_shuffled[:, i:i+batch_size]
                
                self.forward(X_batch)
                self.backward(X_batch, Y_batch)

            if epoch % 5 == 0:
                predictions = self.predict(X)
                acc = np.mean(predictions == Y)
                loss = self.compute_loss(self.forward(X), Y_onehot)
                print(f"Epoch {epoch:2d} | Loss: {loss:.4f} | Accuracy: {acc*100:.2f}%")

    def predict(self, X):
        A3 = self.forward(X)
        return np.argmax(A3, axis=0)

    def save_model(self, filename="model.pkl"):
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2, "W3": self.W3, "b3": self.b3}
        with open(filename, 'wb') as f:
            pickle.dump(params, f)
        print(f"\n 模型已保存至 {filename}")


if __name__ == "__main__":
    npz_file_path = os.path.join('data', 'mnist.npz')
    
    print("正在加载数据集...")
    try:
        X_train, Y_train, X_test, Y_test = load_mnist_npz(npz_file_path)
        print(f"成功加载真实数据！训练集样本数: {len(Y_train)}，测试集样本数: {len(Y_test)}")
    except Exception as e:
        print(f"读取文件失败: {e}")
        print(f"请检查是否将 mnist.npz 放在了 {npz_file_path} 路径下。")
        exit() 

    X_train = normalize(X_train).T
    X_test = normalize(X_test).T

    print("\n开始训练多层感知机 (可能需要几十秒到几分钟，请耐心等待)...")
    model = MLP(input_size=784, hidden1=64, hidden2=32, output_size=10, learning_rate=0.1)
    
    model.train(X_train, Y_train, epochs=30, batch_size=128)

    print("\n正在计算测试集准确率...")
    predictions = model.predict(X_test)
    test_acc = np.mean(predictions == Y_test)
    print(f" 最终测试集准确率: {test_acc * 100:.2f}%")

    model.save_model("model.pkl")
