import pygame
class Checkpoint(object):

	def __init__(self):
		self.value = 1 #.    0                       30                  60                     90                  120                 150                        180               210                  240                 270                   300                330    
		self.coords = [[(375,375),(25,375)],[(375,375),(72,200)],[(375,375),(200,72)],[(375,375),(375,25)],[(375,375),(550,72)],[(375,375),(678,200)],[(375,375),(725,375)],[(375,375),(678,550)],[(375,375),(550,678)],[(375,375),(375,725)],[(375,375),(200,678)],[(375,375),(72,550)]]


	def drawAll(self,screen):
		for c in self.coords:
			pygame.draw.line(screen, (0,0,200), c[0],c[1],3)

	def drawCurrent(self, screen):
		pygame.draw.line(screen, (0,0,200), self.coords[self.value][0],self.coords[self.value][1],3)

	def update(self):
		self.value += 1
		if self.value == len(self.coords):
			self.value = 0

	def reset(self):
		self.value = 1


