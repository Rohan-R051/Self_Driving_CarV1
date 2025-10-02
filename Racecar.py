import math 
from helperfunctions import *
import pygame


class Car(object):
	def __init__(self,xpos,ypos,xvel,yvel,colour):
		self.xpos = xpos
		self.ypos = ypos
		self.xvel = xvel
		self.yvel = yvel
		self.colour = colour
		self.time = 0
		self.splits = [0]
		
		self.driving = False
		self.rotating = "none"
		self.finished = False
		
		self.is_crossing = False
		self.laps = 0
		
		self.top_left = [self.xpos,self.ypos]
		self.top_right = [self.xpos+20,self.ypos]
		self.bottom_left = [self.xpos,self.ypos+40]
		self.bottom_right = [self.xpos+20,self.ypos+40]
		
		self.direction = 0
		self.pointing = 90
	
		self.reset_dir = 0
		self.prev_theta = "pos"

	def draw(self,screen):
		pygame.draw.line(screen,self.colour,self.top_left,self.bottom_left)
		pygame.draw.line(screen,self.colour,self.bottom_right,self.bottom_left)
		pygame.draw.line(screen,self.colour,self.bottom_right,self.top_right)
		pygame.draw.line(screen,(255,255,255),self.top_left,self.top_right)

	def rotate_left(self):
		
		self.direction += 0.5
		self.pointing += 0.5
		
		if self.direction >= 360:
			self.direction -= 360
			
		if self.pointing >= 360:
			self.pointing = 0
			
		self.top_right[1] = self.top_left[1]
		self.top_right[0] = self.top_left[0] 
		self.top_right[1] = self.top_right[1] - (20 * math.sin(self.direction*math.pi/180))
		self.top_right[0] = self.top_right[0] + (20 * math.cos(self.direction*math.pi/180)) 
		
		self.bottom_left[1] = self.top_left[1]
		self.bottom_left[0] = self.top_left[0]
		self.bottom_left[1] = self.bottom_left[1] - (40 * math.sin((self.direction-90)*math.pi/180)) 
		self.bottom_left[0] = self.bottom_left[0] + (40 * math.cos((self.direction-90)*math.pi/180)) 
		
		r = 20*math.sqrt(5)
		ang = math.atan(40/20) * 180/math.pi
		self.bottom_right[1] = self.top_left[1] 
		self.bottom_right[0] = self.top_left[0] 
		self.bottom_right[1] = self.bottom_right[1] - (r * math.sin((self.direction-ang)*math.pi/180)) 
		self.bottom_right[0] = self.bottom_right[0] + (r * math.cos((self.direction-ang)*math.pi/180)) 
		
	def rotate_right(self):
		self.direction -= 0.5
		self.pointing -= 0.5
		
		if self.direction <= -360:
			self.direction += 360
			
		if self.pointing <= 0:
			self.pointing = 360
		
		self.top_left[1] = self.top_right[1]
		self.top_left[0] = self.top_right[0] 
		self.top_left[1] = self.top_left[1] - (20 * math.sin((self.direction+180)*math.pi/180))
		self.top_left[0] = self.top_left[0] + (20 * math.cos((self.direction+180)*math.pi/180))
		
		self.bottom_right[1] = self.top_right[1]
		self.bottom_right[0] = self.top_right[0] 
		self.bottom_right[1] = self.bottom_right[1] - (40 * math.sin((self.direction+270)*math.pi/180))
		self.bottom_right[0] = self.bottom_right[0] + (40 * math.cos((self.direction+270)*math.pi/180))
		
		r = 20*math.sqrt(5)
		ang = math.atan(40/20) * 180/math.pi + 180
		self.bottom_left[1] = self.top_right[1] 
		self.bottom_left[0] = self.top_right[0] 
		self.bottom_left[1] = self.bottom_left[1] - (r * math.sin((self.direction+ang)*math.pi/180)) 
		self.bottom_left[0] = self.bottom_left[0] + (r * math.cos((self.direction+ang)*math.pi/180)) 
	
	def drive(self):
		divisor = 1.2
		
		if self.pointing <= 90:
			dx = 1
			dy = dx * math.tan(self.pointing*math.pi/180)
			total = dx+dy
			self.xvel = (dx / total) / divisor
			self.yvel = (dy / total) / divisor
		elif self.pointing <= 180:
			dx = -1
			dy = dx * math.tan(self.pointing*math.pi/180)
			total = -1 * dx+dy
			self.xvel = (dx / total) / divisor
			self.yvel = (dy / total) / divisor
		elif self.pointing <= 270:
			dx = -1
			dy = dx * math.tan(self.pointing*math.pi/180)
			total =  dx+dy
		
			self.xvel = -1 * (dx / total) / divisor
			self.yvel = -1 * (dy / total) / divisor
		else:
			dx = 1
			dy = dx * math.tan(self.pointing*math.pi/180)
			total =  dx+(-1 * dy)
			
			self.xvel =  (dx / total) / divisor
			self.yvel =  (dy / total) / divisor
		
		self.top_left[0] += self.xvel
		self.top_right[0] += self.xvel
		self.bottom_left[0] += self.xvel
		self.bottom_right[0] += self.xvel
		
		self.top_left[1] -= self.yvel
		self.top_right[1] -= self.yvel
		self.bottom_left[1] -= self.yvel
		self.bottom_right[1] -= self.yvel
		
	def reset(self):
		self.top_left = [self.xpos,self.ypos-40]
		self.top_right = [self.xpos+20,self.ypos-40]
		self.bottom_left = [self.xpos,self.ypos]
		self.bottom_right = [self.xpos+20,self.ypos]
		self.direction = 0
		self.pointing = 90

	

	def draw_lines(self,screen,width):
		# Midpoints of front and back edges and centre 
		front_mid = midpoint(self.top_left,self.top_right)
		back_mid  = midpoint(self.bottom_left,self.bottom_right)
		start = midpoint(front_mid,back_mid)

		# Forward vector (from back toward front), normalized
		fx, fy = directionVector(front_mid,back_mid)
		fx1, fy1 = directionVector(self.top_left,self.top_right)
		fx2, fy2 = directionVector(self.top_right,self.top_left)

		line_len = width+1  # pixels


		fx3, fy3 = fx2 + fx, fy2+fy
		fx4,fy4 = fx1 +fx, fy1+fy
		fx5, fy5 = fx2+fx3, fy2+fy3
		fx6, fy6 = fx1+fx4, fy1+fy4
		fx7, fy7 = fx3+fx, fy3+fy
		fx8, fy8 = fx4+fx, fy4+fy
		
		
		flag = True
		i = 0
		while i < line_len and flag:
			end = (start[0] + fx * i, start[1] + fy * i)
			if not(screen.get_at((round(end[0]),round(end[1]))) in [(0,0,0,255), (0,0,200,255)]):
				flag = False
			i += 1

		flag = True
		i = 0
		while i < line_len and flag:
			end1 = (start[0] + fx1 * i, start[1] + fy1 * i)
			if not(screen.get_at((round(end1[0]),round(end1[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1

		
		flag = True
		i = 0
		while i < line_len and flag:
			end2 = (start[0] + fx2 * i, start[1] + fy2 * i)
			if not(screen.get_at((round(end2[0]),round(end2[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1

		flag = True
		i = 0
		while i < line_len and flag:
			end3 = (start[0] + fx3 * i, start[1] + fy3 * i)
			if not(screen.get_at((round(end3[0]),round(end3[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1

		flag = True
		i = 0
		while i < line_len and flag:
			end4 = (start[0] + fx4 * i, start[1] + fy4 * i)
			if not(screen.get_at((round(end4[0]),round(end4[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1
		flag = True
		i = 0
		while i < line_len and flag:
			end5 = (start[0] + fx5 * i, start[1] + fy5 * i)
			if not(screen.get_at((round(end5[0]),round(end5[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1
		flag = True
		i = 0
		while i < line_len and flag:
			end6 = (start[0] + fx6 * i, start[1] + fy6 * i)
			if not(screen.get_at((round(end6[0]),round(end6[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1
		flag = True
		i = 0
		while i < line_len and flag:
			end7 = (start[0] + fx7 * i, start[1] + fy7 * i)
			if not(screen.get_at((round(end7[0]),round(end7[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1
		flag = True
		i = 0
		while i < line_len and flag:
			end8 = (start[0] + fx8 * i, start[1] + fy8 * i)
			if not(screen.get_at((round(end8[0]),round(end8[1]))) in [(0,0,0,255),(0,0,200,255)]):
				flag = False
			i += 1

		pygame.draw.line(screen, (255, 0, 0), start, end, 2)
		pygame.draw.line(screen, (255,0,0),start,end1, 2)
		pygame.draw.line(screen, (255,0,0),start,end2, 2)
		pygame.draw.line(screen, (255,0,0),start,end3, 2)
		pygame.draw.line(screen, (255,0,0),start,end4, 2)
		pygame.draw.line(screen, (255,0,0),start,end5, 2)
		pygame.draw.line(screen, (255,0,0),start,end6, 2)
		pygame.draw.line(screen, (255,0,0),start,end7, 2)
		pygame.draw.line(screen, (255,0,0),start,end8, 2)

		#print(distance(start,end))
		#print(distance(start,end1))
		#print(distance(start,end2))
		#print(distance(start,end3))
		#print(distance(start,end4))

		return [distance(start,end)/width, distance(start,end1)/width,distance(start,end2)/width,distance(start,end3)/width,distance(start,end4)/width,distance(start,end5)/width,distance(start,end6)/width,distance(start,end7)/width,distance(start,end8)/width] 


	
	def off_track(self,screen,checkpoint):
		pixel_color = screen.get_at((round(self.top_left[0]),round(self.top_left[1])))
		pixel_color1 = screen.get_at((round(self.top_right[0]),round(self.top_right[1])))
		if pixel_color in [(0,0,0,255),(0,0,200,255)] and pixel_color1 in [(0,0,0,255),(0,0,200,255)]:
			if pixel_color == (0,0,200,255) or pixel_color1 == (0,0,200,255):
				checkpoint.update()
			return False
		return True

			
	def crossed_line(self,lapnum,time):
		finishy = 200
		if (self.top_left[1] <= finishy and self.bottom_left[1] > finishy) or (self.top_right[1] <= finishy and self.bottom_right[1] > finishy):
			if not(self.is_crossing):
				self.is_crossing = True
				self.laps += 1
				if self.laps != 1:
					total = 0
					for i in range(len(self.splits)):
						total += self.splits[i]
					self.splits.append(round(time-total,2))
				if self.laps > lapnum:
					self.laps -= 1
					self.time = time
					return True
		else:
			self.is_crossing = False
		return False
