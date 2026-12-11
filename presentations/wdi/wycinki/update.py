yield singleGradientValue

learningRateValue = self.learningRate.call(epochIndex)

self.layers[i].weights[k][l] -= singleGradientValue * learningRateValue
