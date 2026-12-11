    singleWeightedSum += self.weights[i][j] * inputs[i][j]

# a bias, it is the last on inputs
singleWeightedSum += self.weights[i][self._inputsCount]
