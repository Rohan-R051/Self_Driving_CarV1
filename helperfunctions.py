import math 

def normalise(a,b):
	f_len = math.hypot(a, b) or 1.0
	return a/f_len, b/f_len

def distance(pointa, pointb):
	xdiff = pointa[0]-pointb[0]
	ydiff = pointa[1]-pointb[1]
	return math.sqrt(xdiff**2 + ydiff**2)

def midpoint(a,b):
	return ((a[0]+b[0])/2,(a[1]+b[1])/2)

def directionVector(a,b):
	fx, fy = (a[0] - b[0], a[1] - b[1])
	return  normalise(fx,fy)

