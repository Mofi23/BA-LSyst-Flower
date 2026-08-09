# Hand Tracking OSC mit Azure Kinect und MediaPipe

Dieses Projekt liest Videodaten von einer Azure Kinect-Kamera, erkennt Handlandmarks mit MediaPipe und sendet die erkannten Handdaten per OSC an TouchDesigner.

> Hinweis: Dieses Projekt ist für Windows ausgelegt, da `pyk4a` nur mit der Azure Kinect SDK für Windows funktioniert.

## Voraussetzungen

- Windows 10 oder Windows 11
- Azure Kinect DK mit aktivierter Kamera und installiertem Sensor-Kabel
- Python 3.8 bis 3.11 installiert
- Internetzugang für die Installation von Python-Paketen und den manuellen Download des MediaPipe-Modells

## Schritte zur Einrichtung

### 1. Python installieren

1. Lade Python 3.8, 3.9, 3.10 oder 3.11 von https://www.python.org/downloads/ herunter.
2. Installiere Python und aktiviere während der Installation die Option **Add Python to PATH**.
3. Überprüfe die Installation in einer Eingabeaufforderung:

```powershell
python --version
pip --version
```

### 2. Azure Kinect SDK und Sensor SDK installieren

1. Besuche die Azure Kinect SDK-Seite:
   - https://learn.microsoft.com/en-us/previous-versions/azure/kinect-dk/sensor-sdk-download
2. Installiere die folgenden Komponenten:
   - Azure Kinect Sensor SDK
3. Starte den Rechner neu, wenn die Installation es verlangt.

### 3. Projektordner öffnen

1. Öffne den Ordner `handtracking` in VS Code.
2. Überprüfe, dass folgende Dateien vorhanden sind:
   - `hand_tracking_osc.py`
   - `requirements.txt`

### 4. Virtuelle Umgebung erstellen und aktivieren

Öffne das Terminal im Projektordner und führe aus:

```powershell
python -m venv .venv
```

Aktiviere die Umgebung:

```powershell
.venv\Scripts\activate
```

### 5. Python-Pakete installieren

Nachdem die virtuelle Umgebung aktiviert ist, installiere dort die Abhängigkeiten mit:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 6. MediaPipe `hand_landmarker.task` Modell herunterladen

1. Besuche die MediaPipe Releases oder die MediaPipe Resources Seite:
   - https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
2. Suche nach dem Modell `hand_landmarker (full)` im Abschnitt Models.
3. Lade die Datei herunter.
4. Lege die Datei in das Projektverzeichnis `handtracking`.

> Wichtig: Der Pfad zur Datei lautet im Skript `hand_landmarker.task` im selben Ordner wie `hand_tracking_osc.py`.

### 7. Azure Kinect Kamera anschließen und testen

1. Schließe die Azure Kinect DK an den PC an.
2. Öffne den Geräte-Manager, um sicherzustellen, dass die Kamera erkannt wird.
3. Starte bei Bedarf die Azure Kinect Viewer-Anwendung, um zu prüfen, ob Bilddaten empfangen werden.

### 8. TouchDesigner / OSC konfigurieren

- Das Skript sendet OSC an `127.0.0.1:7000`.
- Stelle sicher, dass TouchDesigner geöffnet ist und auf diesem Host und Port hören kann.
- Falls notwendig, passe `OSC_IP` und `OSC_PORT` in `hand_tracking_osc.py` an.

## Programm starten

Sobald die virtuelle Umgebung aktiv ist und die Abhängigkeiten installiert sind, starte das Programm mit:

```powershell
python hand_tracking_osc.py
```

- Ein OpenCV-Fenster zeigt die Kamerabilder und die Handerkennung.
- Drücke `q`, um das Programm zu beenden.

## Wichtige Hinweise

- `pyk4a` funktioniert nur auf Windows mit installiertem Azure Kinect SDK.
- `hand_landmarker.task` muss manuell heruntergeladen und im Projektordner abgelegt werden.
- Das Skript verwendet die Kamerabilder der Azure Kinect und sendet nur dann OSC-Daten, wenn Hände erkannt und im ROI erkannt werden.

## Fehlerbehebung

- `ImportError` oder `DLL load failed`: Stelle sicher, dass das Azure Kinect SDK installiert ist und die Kamera vom System erkannt wird.
- `hand_landmarker.task` nicht gefunden: Lege die Datei ins Projektverzeichnis.
- Keine Handdaten in TouchDesigner: Prüfe `OSC_IP`, `OSC_PORT` und ob der Receiver aktiv ist.

---

Viel Spaß beim Ausprobieren!