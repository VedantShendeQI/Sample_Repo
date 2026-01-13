# snake_pygame.py
import pygame
import random
import sys

pygame.init()
# --- Config ---
CELL = 20
COLS, ROWS = 30, 20
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL
FPS = 12

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (0, 200, 0)
RED = (200, 0, 0)
BLUE = (0, 150, 255)
GRAY = (40, 40, 40)

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Snake (Pygame)")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 36)

def draw_cell(pos, color):
    x, y = pos
    rect = pygame.Rect(x * CELL, y * CELL, CELL, CELL)
    pygame.draw.rect(screen, color, rect)

def random_food(snake):
    while True:
        pos = (random.randrange(COLS), random.randrange(ROWS))
        if pos not in snake:
            return pos

def game_over_screen(score):
    text = font.render(f"Game Over! Score: {score}. Press R to restart or Q to quit", True, WHITE)
    screen.blit(text, (20, HEIGHT // 2 - 20))
    pygame.display.flip()
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    waiting = False
                if event.key == pygame.K_q:
                    pygame.quit(); sys.exit()
        clock.tick(10)

def main():
    direction = (1, 0)  # start moving right
    snake = [(COLS // 2 - i, ROWS // 2) for i in range(3)]  # head at index 0
    food = random_food(snake)
    score = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                # Prevent reversing direction directly
                if event.key in (pygame.K_UP, pygame.K_w) and direction != (0, 1):
                    direction = (0, -1)
                elif event.key in (pygame.K_DOWN, pygame.K_s) and direction != (0, -1):
                    direction = (0, 1)
                elif event.key in (pygame.K_LEFT, pygame.K_a) and direction != (1, 0):
                    direction = (-1, 0)
                elif event.key in (pygame.K_RIGHT, pygame.K_d) and direction != (-1, 0):
                    direction = (1, 0)

        head_x, head_y = snake[0]
        dx, dy = direction
        new_head = ((head_x + dx) % COLS, (head_y + dy) % ROWS)  # wrap-around

        # Collision with self?
        if new_head in snake:
            game_over_screen(score)
            return main()

        snake.insert(0, new_head)
        if new_head == food:
            score += 1
            food = random_food(snake)
        else:
            snake.pop()  # move forward (remove tail)

        # Draw
        screen.fill(BLACK)
        # grid (optional)
        for x in range(0, WIDTH, CELL):
            pygame.draw.line(screen, GRAY, (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, CELL):
            pygame.draw.line(screen, GRAY, (0, y), (WIDTH, y))

        draw_cell(food, RED)
        # draw head differently
        draw_cell(snake[0], BLUE)
        for segment in snake[1:]:
            draw_cell(segment, GREEN)

        score_text = font.render(f"Score: {score}", True, WHITE)
        screen.blit(score_text, (8, 8))

        pygame.display.flip()
        clock.tick(FPS)

if __name__ == "__main__":
    main()
