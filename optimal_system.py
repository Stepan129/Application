import math
import pygame
import matplotlib.pyplot as plt
import numpy as np
import sys
from pygame.locals import *
from scipy.integrate import solve_ivp
import datetime
import os

pygame.init()

# --- Константи ---
WIDTH, HEIGHT = 900, 700
BG_COLOR = (220, 220, 220)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
RED = (200, 50, 50)
GREEN = (50, 180, 100)
BLUE = (70, 120, 200)
YELLOW = (240, 200, 50)
ACTIVE_COLOR = (100, 100, 255)

# Темні насичені кнопки
DARK_BUTTON = (45, 45, 90)
DARK_BUTTON_HOVER = (70, 70, 130)

FONT = pygame.font.SysFont("arial", 20)
TITLE_FONT = pygame.font.SysFont("arial", 26, bold=True)
SMALL_FONT = pygame.font.SysFont("arial", 18)

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Застосунок візуалізуції бойових дій")

last_figure = None

# --- Віконце довідки ---
HELP_BOX = pygame.Rect(10, 10, 35, 35)

# --- Текстові поля ---
class InputBox:
    def __init__(self, x, y, w, h, text='', center_label=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.color = GRAY
        self.text = text
        self.txt_surface = FONT.render(text, True, BLACK)
        self.active = False
        self.hovered = False
        self.center_label = center_label

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        if event.type == pygame.KEYDOWN:
            if self.active:
                if event.key == pygame.K_RETURN:
                    self.active = False
                elif event.key == pygame.K_BACKSPACE:
                    self.text = self.text[:-1]
                else:
                    self.text += event.unicode
                self.txt_surface = FONT.render(self.text, True, BLACK)

    def update(self):
        if self.active or self.hovered:
            self.color = ACTIVE_COLOR
        else:
            self.color = GRAY

    def draw(self, screen):
        pygame.draw.rect(screen, WHITE, self.rect)
        pygame.draw.rect(screen, self.color, self.rect, 2)
        screen.blit(self.txt_surface, (self.rect.x+5, self.rect.y+5))
        if self.center_label:
            label_surface = FONT.render(self.center_label, True, BLACK)
            screen.blit(label_surface, (self.rect.x - 70, self.rect.y + 5))

    def get_value(self):
        try:
            return float(self.text)
        except ValueError:
            return 0.0


# --- Кнопки ---
class Button:
    def __init__(self, text, x, y, w, h, color, action=None):
        self.rect = pygame.Rect(x, y, w, h)
        self.base_color = color
        self.hover_color = DARK_BUTTON_HOVER
        self.color = self.base_color
        self.text = text
        self.txt_surface = FONT.render(text, True, WHITE)
        self.action = action

    def draw(self, screen):
        pygame.draw.rect(screen, self.color, self.rect, border_radius=6)
        pygame.draw.rect(screen, BLACK, self.rect, 2, border_radius=6)
        screen.blit(self.txt_surface, (self.rect.centerx - self.txt_surface.get_width() // 2,
                                       self.rect.centery - self.txt_surface.get_height() // 2))

    def handle_event(self, event):
        pos = pygame.mouse.get_pos()
        if self.rect.collidepoint(pos):
            self.color = self.hover_color
            if event.type == pygame.MOUSEBUTTONDOWN and self.action:
                self.action()
        else:
            self.color = self.base_color


# --- Система рівнянь ---
def lanchester_system(t, y, a1, b1, c1, u, a2, b2, c2, v):
    y1, y2 = y
    dy1dt = -a1*y1 - b1*y1*y2 - c1*y2 + u
    dy2dt = -a2*y2 - b2*y1*y2 - c2*y1 + v
    return [dy1dt, dy2dt]


def run_simulation():
    y1_0 = input_boxes['y1'].get_value()
    y2_0 = input_boxes['y2'].get_value()
    a1 = input_boxes['a1'].get_value()
    b1 = input_boxes['b1'].get_value()
    c1 = input_boxes['c1'].get_value()
    u = input_boxes['u'].get_value()
    a2 = input_boxes['a2'].get_value()
    b2 = input_boxes['b2'].get_value()
    c2 = input_boxes['c2'].get_value()
    v = input_boxes['v'].get_value()
    t_max = input_boxes['time'].get_value()

    name1 = input_boxes['name1'].text or "Армія 1"
    name2 = input_boxes['name2'].text or "Армія 2"

    def stop_event(t, y, a1, b1, c1, u, a2, b2, c2, v):
        return min(y[0], y[1])
    stop_event.terminal = True
    stop_event.direction = -1

    t_eval = np.linspace(0, t_max, 1000)

    sol = solve_ivp(
        lanchester_system,
        [0, t_max],
        [y1_0, y2_0],
        args=(a1, b1, c1, u, a2, b2, c2, v),
        t_eval=t_eval,
        events=stop_event
    )

    final_y1 = sol.y[0][-1]
    final_y2 = sol.y[1][-1]

    if final_y1 <= 0 and final_y2 <= 0:
        result_text = f"Обидві армії знищені!"
    elif final_y1 <= 0:
        result_text = f"{name1} знищено. У {name2} залишилось {math.floor(final_y2):.1f} військ."
    elif final_y2 <= 0:
        result_text = f"{name2} знищено. У {name1} залишилось {math.floor(final_y1):.1f} військ."
    else:
        result_text = (
            f"Бій завершено.\n"
            f"{name1}: {math.floor(final_y1):.1f} військ\n"
            f"{name2}: {math.floor(final_y2):.1f} військ"
        )

    # --- Графік ---
    plt.figure()
    plt.plot(sol.t, sol.y[0], label=name1, color='blue')
    plt.plot(sol.t, sol.y[1], label=name2, color='red')
    plt.xlabel("Час")
    plt.ylabel("Кількість військ")
    plt.title("Динаміка бою")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("графік_битви.png")
    plt.show()

    global last_figure
    last_figure = plt.gcf()

    show_message(result_text)


def save_last_figure():
    global last_figure
    if last_figure:
        os.makedirs("графіки", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join("графіки", f"графік_битви_{timestamp}.png")
        last_figure.savefig(filename)
        print(f"Графік збережено як {filename}")
    else:
        print("Немає графіка для збереження.")


def show_message(text):
    font = pygame.font.SysFont(None, 32)
    lines = text.split('\n')
    width = max(font.size(line)[0] for line in lines) + 40
    height = len(lines) * 40 + 40

    message_box = pygame.Surface((width, height))
    message_box.fill((240, 240, 240))
    pygame.draw.rect(message_box, (0, 0, 0), message_box.get_rect(), 2)

    for i, line in enumerate(lines):
        rendered = font.render(line, True, (0, 0, 0))
        message_box.blit(rendered, (20, 20 + i * 40))

    screen.blit(message_box, ((WIDTH - width) // 2, (HEIGHT - height) // 2))
    pygame.display.flip()

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            elif event.type == pygame.KEYDOWN or event.type == pygame.MOUSEBUTTONDOWN:
                waiting = False


def show_help_window():
    # Створюємо нове вікно
    help_width, help_height = 500, 300
    help_screen = pygame.display.set_mode((help_width, help_height))
    pygame.display.set_caption("Пояснення коефіцієнтів")

    help_text = [
        "Пояснення коефіцієнтів:",
        "a1, a2 – коефіцієнт небойових втрат",
        "b1, b2 – інтенсивність взаємного ураження",
        "c1, c2 – коефіцієнти бойових втрат",
        "u, v – зовнішні підкріплення",
        "y1, y2 – початкові сили",
        "",
        "Натисніть будь-яку клавішу або клік мишкою, щоб повернутися."
    ]

    running_help = True
    while running_help:
        help_screen.fill((240, 240, 240))
        y_offset = 20
        for line in help_text:
            rendered = FONT.render(line, True, BLACK)
            help_screen.blit(rendered, (20, y_offset))
            y_offset += 35
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            elif event.type == pygame.KEYDOWN or event.type == pygame.MOUSEBUTTONDOWN:
                running_help = False

    # Повертаємося до основного вікна
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Застосунок візуалізуції бойових дій")

def reset_battle():
    for key in input_boxes:
        input_boxes[key].text = '0'
        input_boxes[key].txt_surface = FONT.render('0', True, BLACK)
    input_boxes['name1'].text = ''
    input_boxes['name1'].txt_surface = FONT.render('', True, BLACK)
    input_boxes['name2'].text = ''
    input_boxes['name2'].txt_surface = FONT.render('', True, BLACK)


# --- Поля вводу ---
input_boxes = {
    'name1': InputBox(150, 130, 100, 30, center_label='Армія 1:'),
    'name2': InputBox(650, 130, 100, 30, center_label='Армія 2:'),
    'y1': InputBox(150, 190, 100, 30, '0', center_label='y1='),
    'a1': InputBox(150, 230, 100, 30, '0', center_label='a1='),
    'b1': InputBox(150, 270, 100, 30, '0', center_label='b1='),
    'c1': InputBox(150, 310, 100, 30, '0', center_label='c1='),
    'u':  InputBox(150, 350, 100, 30, '0', center_label='u='),
    'y2': InputBox(650, 190, 100, 30, '0', center_label='y2='),
    'a2': InputBox(650, 230, 100, 30, '0', center_label='a2='),
    'b2': InputBox(650, 270, 100, 30, '0', center_label='b2='),
    'c2': InputBox(650, 310, 100, 30, '0', center_label='c2='),
    'v':  InputBox(650, 350, 100, 30, '0', center_label='v='),
    'time': InputBox(370, 420, 150, 30, '10', center_label='t:')
}

# --- Кнопки ---
buttons = [
    Button("Запустити", 180, 540, 160, 40, DARK_BUTTON, run_simulation),
    Button("Новий бій", 560, 540, 160, 40, DARK_BUTTON, reset_battle),
    Button("Зберегти графік", 370, 540, 150, 40, DARK_BUTTON, save_last_figure),
]

# --- Основний цикл ---
running = True
while running:
    screen.fill(BG_COLOR)

    for event in pygame.event.get():
        if event.type == QUIT:
            running = False

        # Натискання на кнопку довідки
        if event.type == pygame.MOUSEBUTTONDOWN:
            if HELP_BOX.collidepoint(event.pos):
                show_help_window()

        for box in input_boxes.values():
            box.handle_event(event)
        for button in buttons:
            button.handle_event(event)

    # Назва та формула
    title = TITLE_FONT.render("Узагальнена модель Ланчестера", True, BLACK)
    screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 10))

    equation_image = pygame.image.load("model2.jpg")
    screen.blit(equation_image, (WIDTH // 2 - equation_image.get_width() // 2, 50))

    # Відмальовка "?"
    pygame.draw.rect(screen, (200, 200, 255), HELP_BOX, border_radius=6)
    pygame.draw.rect(screen, BLACK, HELP_BOX, 2, border_radius=6)
    q_mark = FONT.render("?", True, BLACK)
    screen.blit(q_mark, (HELP_BOX.x + 10, HELP_BOX.y + 5))

    for box in input_boxes.values():
        box.update()
        box.draw(screen)

    for button in buttons:
        button.draw(screen)

    pygame.display.flip()

pygame.quit()
sys.exit()
