# Шрифт

Основной рендеринг использует только **Consolas Bold** (файл `consolab.ttf`),
как в референсе (`pygame.font.SysFont("consolas", ..., bold=True)`).

## Где его берёт движок

Автоматически, по порядку:

1. `%WINDIR%\Fonts\consolab.ttf` (обычно `C:\Windows\Fonts\consolab.ttf`)
2. `%LOCALAPPDATA%\Microsoft\Windows\Fonts\consolab.ttf` (установка для одного пользователя)

Consolas входит в состав Windows 11. Если файла нет, установите Consolas
(например, вместе с Microsoft Office или Visual Studio). Копировать шрифт в
проект не нужно.

Если файл найден, но это не Consolas Bold (другое семейство, Regular, Italic),
программа остановится с ошибкой: подмена шрифта не допускается.

## DejaVuSansMono.ttf

Файл `assets/fonts/DejaVuSansMono.ttf` с прошлого этапа больше не используется
для рендеринга. Его можно оставить или удалить, на работу движка он не влияет.
