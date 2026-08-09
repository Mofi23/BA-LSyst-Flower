# BA-LSyst-Flower
Bachelorarbeit zum Thema "Konzeption und Entwicklung einer entspannenden interaktiven Installation mittels TouchDesigner".

![Alternativtext](Interaktion-Demo.jpg)

## Anleitung

1. Schritt: Lese zuerst die ReadMe für das Handtracking im Ordner `handtracking`.
   - Öffne den Ordner `handtracking`.
   - Gehe die Anleitung Schritt für Schritt durch.

2. Schritt: Lade die neueste Version von TouchDesigner (TD) für Windows herunter und installiere sie (https://derivative.ca/download).
   - Öffne danach die TouchDesigner-Datei `BA-flower.toe`.
   - Stelle sicher, dass TouchDesigner fehlerfrei startet und die Datei lädt.

3. Schritt: Starte parallel das Handtracking-Skript.
   - Öffne ein Terminal oder eine Konsole im Ordner `handtracking`.
   - Führe `python hand_tracking_osc.py` aus.
   - Überprüfe, dass das Skript ohne Fehler läuft und Daten sendet.

## Überprüfen der eingebundenen Dateien in TouchDesigner

Überprüfe, ob folgende Dateien in `BA-flower.toe` eingebunden sind:

| TD Operator | Parameter | Datei |
|-------------|-----------|-------|
| `text1`, `text2`, `text4` | Font File | `Unbounded-Bold.ttf` |
| `moviefilein1` | File | `Hand-grafik-filled.png` |
| `moviefilein2` | File | `Hand-grafik-2.png` |
| `moviefilein4` | File | `leafcolor.png` |
| `moviefilein5` | File | `painted.png` |
| `leaf` | Geometry File | `leaf-small-colored.obj` |
| `flowerpetal` | Geometry File | `flower-petal-new-color.obj` |
| `ambient_sound` | File | `siarhei_korbut-forest-391164.mp3` |
| `noise_sound` | File | `yourugor-tv-static-noise-291374.mp3` |

## Ergebnis

Wenn alle Schritte erfolgreich ausgeführt wurden, sollte die interaktive Installation funktionieren und sowohl TouchDesigner als auch das Handtracking-Skript miteinander kommunizieren.

*Viel Spaß beim Entspannen.*
