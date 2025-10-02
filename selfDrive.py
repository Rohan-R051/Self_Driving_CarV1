import pygame 
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from helperfunctions import *
from Racecar import *
from Checkpoints import *

pygame.init()
width = 750
screen = pygame.display.set_mode((width,width))





car = Car(150,350,0,0,(255,0,0))
checkpoint = Checkpoint()
loop = True
while loop:
	screen.fill((150,150,150))
	pygame.draw.circle(screen, (0,0,0), (375,375), 350, 250)
	checkpoint.drawCurrent(screen)

	
	

	for event in pygame.event.get():
		if event.type == pygame.QUIT:
			loop = False
		if event.type == pygame.KEYDOWN:
			if car.driving:
				if event.key == pygame.K_RIGHT:
					car.rotating = "right"
				elif event.key == pygame.K_LEFT:
					car.rotating = "left"
			if event.key == pygame.K_UP:
				car.driving = True
		if event.type == pygame.KEYUP:
			if event.key == pygame.K_RIGHT and car.rotating=="right":
				car.rotating = "none"
			elif event.key == pygame.K_LEFT and car.rotating=='left':
				car.rotating = "none"
			if event.key == pygame.K_UP:
				car.driving = False

	if car.rotating == "right":
		car.rotate_right()
	if car.rotating == "left":
		car.rotate_left()
	if car.driving:
		car.drive()
	if car.off_track(screen,checkpoint):
		car.reset()
		checkpoint.reset()
	distances = car.draw_lines(screen,width)
	car.draw(screen)
	pygame.display.update()
