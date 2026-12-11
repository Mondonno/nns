def call(self, input):
    if input > 0:
        return self.coefficient * input + self.bias
    else:
        return 0
