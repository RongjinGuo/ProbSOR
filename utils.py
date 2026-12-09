import math


class BBox:
    def __init__(self, bbox: dict):
        self.x1 = bbox["x1"]
        self.y1 = bbox["y1"]
        self.x2 = bbox["x2"]
        self.y2 = bbox["y2"]

    def toint(self):
        x1 = int(math.floor(self.x1))
        y1 = int(math.floor(self.y1))
        x2 = int(math.ceil(self.x2))
        y2 = int(math.ceil(self.y2))
        return x1, y1, x2, y2

    def intersection(self, bbox):
        x1 = max(self.x1, bbox.x1)
        y1 = max(self.y1, bbox.y1)
        x2 = min(self.x2, bbox.x2)
        y2 = min(self.y2, bbox.y2)
        return BBox({"x1": x1, "y1": y1, "x2": x2, "y2": y2})

    def area(self):
        w = max(self.x2 - self.x1, 0)
        h = max(self.y2 - self.y1, 0)
        return h * w

    def iou(self, bbox):
        s = self.intersection(bbox).area()
        u = self.area() + bbox.area() - s
        return s / u if u else 0.0

    def scale(self, r_x, r_y):
        self.x1 = self.x1 * r_x
        self.y1 = self.y1 * r_y
        self.x2 = self.x2 * r_x
        self.y2 = self.y2 * r_y

    def todict(self):
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}

    def __str__(self):
        return str(self.todict())

    def __repr__(self):
        return self.__str__()
