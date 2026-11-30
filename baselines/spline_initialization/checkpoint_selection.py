"""Validation checkpoints for a fixed update budget."""


class Selection:
    def __init__(self, every, limit):
        self.every = every
        self.limit = limit
        self.validations = []
        self.best_update = None
        self.best_score = float("-inf")
        self.model = None

    def due(self, update):
        return 0 < update <= self.limit and (update % self.every == 0 or update == self.limit)

    def record(self, update, score, snapshot):
        self.validations.append({"update": update, "validation_pct": score})
        if score > self.best_score:
            self.model = snapshot()
            self.best_score = score
            self.best_update = update

    def curve(self):
        return {"validations": self.validations, "best_update": self.best_update}

    def checkpoint(self):
        return {"model": self.model, "selected_update": self.best_update, "validation_pct": self.best_score}
