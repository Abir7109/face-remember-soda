import insightface
from insightface.app import FaceAnalysis
a = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
a.prepare(ctx_id=0, det_size=(640, 640))
print("Model loaded OK")
