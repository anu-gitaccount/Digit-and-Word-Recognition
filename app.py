

import sys
import os
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import threading
from train import train_model
from predict import Predictor
from utils import load_model
from model import DigitCNN
import numpy as np

class DrawingCanvas(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(280, 280)
        self.setStyleSheet("""
            QLabel {
                background: white; /* Changed from transparent to solid white */
                border: 3px solid #e2e8f0;
                border-radius: 12px;
            }
        """)
        
        # INVISIBLE INK FIX: Use RGB32 instead of ARGB32, and fill with white
        self.image = QImage(280, 280, QImage.Format_RGB32)
        self.image.fill(Qt.white) 
        
        self.last_point = QPoint()
        self.drawing = False
        self.setMouseTracking(True)
    
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = True
            self.last_point = event.pos()
    
    def mouseMoveEvent(self, event):
        if self.drawing and event.buttons() & Qt.LeftButton:
            painter = QPainter(self.image)
            # Using a black pen on the white background
            painter.setPen(QPen(Qt.black, 20, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawLine(self.last_point, event.pos())
            self.last_point = event.pos()
            self.update()
    
    def mouseReleaseEvent(self, event):
        self.drawing = False
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image)
    
    def clear(self):
        # Fill with white when clearing
        self.image.fill(Qt.white)
        self.update()
    
    def get_image(self):
        # 1. Convert to a standard 3-color RGB format (no alpha channel to mess up the math)
        qimg = self.image.scaled(280, 280).convertToFormat(QImage.Format_RGB888)
        
        # 2. THE CRASH FIX: Get the pointer and explicitly tell NumPy its size
        ptr = qimg.bits()
        ptr.setsize(qimg.byteCount())
        
        # 3. Safely reshape it into a NumPy array (Height, Width, 3 Colors)
        img_array = np.array(ptr).reshape(qimg.height(), qimg.width(), 3)
        
        # 4. Convert to a PIL Image so your predict.py can read it
        return Image.fromarray(img_array)

class ModernCard(QWidget):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)
        
        title_label = QLabel(title)
        title_label.setObjectName("title")
        title_label.setAlignment(Qt.AlignCenter)
        
        layout.addWidget(title_label)
        self.setLayout(layout)
        
       
        self.setStyleSheet("""
            #card {
                background: white;
                border-radius: 16px;
                border: 1px solid #e5e7eb;
            }
            #card:hover {
                border: 1px solid #3b82f6;
            }
            #title {
                font-size: 20px;
                font-weight: 700;
                color: #1f2937;
                padding: 10px;
            }
        """)


class TrainingWorker(QThread):
    progress_update = pyqtSignal(int, int, float, float, float)
    training_done = pyqtSignal(dict) 

    def __init__(self, epochs):
        super().__init__()
        self.epochs = epochs

    def run(self):
        results = train_model(self.epochs, self.emit_progress)
        self.training_done.emit(results)

    def emit_progress(self, epoch, total_epochs, train_loss, train_acc, val_acc):
        self.progress_update.emit(epoch, total_epochs, train_loss, train_acc, val_acc)

class TrainingCard(ModernCard):
    training_finished = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__(" Train Model")
        self.model_trained = False
        
        epochs_layout = QHBoxLayout()
        epochs_label = QLabel("Epochs:")
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(5, 50)
        self.epochs_spin.setValue(10)
        epochs_layout.addWidget(epochs_label)
        epochs_layout.addWidget(self.epochs_spin)
        epochs_layout.addStretch()
        
        self.train_btn = QPushButton(" Train Model")
        self.train_btn.setObjectName("trainBtn")
        self.train_btn.clicked.connect(self.start_training)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        
        self.status_label = QLabel("Ready to train...")
        
        self.metrics_layout = QVBoxLayout()
        self.train_loss_label = QLabel("Training Loss: --")
        self.train_acc_label = QLabel("Training Acc: --")
        self.val_acc_label = QLabel("Validation Acc: --")
        self.metrics_layout.addWidget(self.train_loss_label)
        self.metrics_layout.addWidget(self.train_acc_label)
        self.metrics_layout.addWidget(self.val_acc_label)
        
        layout = self.layout()
        layout.addLayout(epochs_layout)
        layout.addWidget(self.train_btn)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        layout.addLayout(self.metrics_layout)
        
        self.setStyleSheet(self.styleSheet() + """
            QPushButton#trainBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #10b981, stop:1 #059669);
                color: white;
                border: none;
                border-radius: 12px;
                padding: 12px;
                font-size: 16px;
                font-weight: 600;
            }
            QPushButton#trainBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #059669, stop:1 #047857);
            }
            QPushButton#trainBtn:disabled {
                background: #9ca3af;
            }
            QProgressBar {
                border: 2px solid #e5e7eb;
                border-radius: 10px;
                text-align: center;
                background: #f3f4f6;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #10b981, stop:1 #059669);
                border-radius: 8px;
            }
        """)
    
    def start_training(self):
        self.train_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.status_label.setText("Training model...")
        
        epochs = self.epochs_spin.value()
        self.worker = TrainingWorker(epochs)
        
        # Connect signals directly to methods, no QTimer needed!
        self.worker.progress_update.connect(self.update_progress)
        self.worker.training_done.connect(self.training_complete) 
        
        self.worker.start()
    
    def update_progress(self, epoch, total_epochs, train_loss, train_acc, val_acc):
        progress = int((epoch + 1) / total_epochs * 100)
        self.progress_bar.setValue(progress)
        self.update_metrics(train_loss, train_acc, val_acc)
    
    def update_metrics(self, train_loss, train_acc, val_acc):
        self.train_loss_label.setText(f"Training Loss: {train_loss:.4f}")
        self.train_acc_label.setText(f"Training Acc: {train_acc:.2f}%")
        self.val_acc_label.setText(f"Validation Acc: {val_acc:.2f}%")

    def training_complete(self, results):
        self.model_trained = True
        self.train_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText(f"✅ Training complete! Val Acc: {results['final_val_acc']:.2f}%")
        self.training_finished.emit(results)

class PredictionCard(ModernCard):
    def __init__(self):
        super().__init__(" Prediction Result")
        self.predictor = Predictor()
        
        self.prediction_label = QLabel("Draw a digit and click Predict!")
        self.prediction_label.setAlignment(Qt.AlignCenter)
        self.prediction_label.setObjectName("prediction")
        self.prediction_label.setStyleSheet("""
            #prediction {
                font-size: 64px;
                font-weight: 800;
                color: #6b7280;
                min-height: 100px;
            }
        """)
        
        self.confidence_label = QLabel("")
        self.confidence_label.setAlignment(Qt.AlignCenter)
        self.confidence_label.setStyleSheet("""
            font-size: 18px;
            font-weight: 600;
            color: #6b7280;
            padding: 10px;
        """)
        
        layout = self.layout()
        layout.addWidget(self.prediction_label)
        layout.addWidget(self.confidence_label)
    
    def show_prediction(self, digit, confidence):
        self.prediction_label.setText(str(digit))
        self.prediction_label.setStyleSheet("""
            #prediction {
                font-size: 64px;
                font-weight: 800;
                color: #3b82f6;
                min-height: 100px;
            }
        """)
        self.confidence_label.setText(f"Confidence: {confidence:.1f}%")
        self.confidence_label.setStyleSheet("""
            font-size: 18px;
            font-weight: 600;
            color: #10b981;
            padding: 10px;
        """)

class HistoryCard(ModernCard):
    def __init__(self):
        super().__init__(" Prediction History")
        self.history_list = QListWidget()
        self.history_list.setStyleSheet("""
            QListWidget {
                border: none;
                background: transparent;
            }
            QListWidget::item {
                padding: 12px;
                border-bottom: 1px solid #f3f4f6;
                font-size: 16px;
            }
            QListWidget::item:selected {
                background: #dbeafe;
                border-radius: 8px;
            }
        """)
        
        clear_history_btn = QPushButton(" Clear History")
        clear_history_btn.clicked.connect(self.clear_history)
        
        layout = self.layout()
        layout.addWidget(self.history_list)
        layout.addWidget(clear_history_btn)
    
    def add_prediction(self, digit, confidence):
        item_text = f"Predicted: {digit} | Confidence: {confidence:.1f}%"
        self.history_list.addItem(item_text)
        self.history_list.scrollToBottom()
    
    def clear_history(self):
        self.history_list.clear()

class PlotCard(ModernCard):
    def __init__(self):
        super().__init__(" Training Analytics")
        self.figure = Figure(figsize=(5, 3))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("border: none;")
        layout = self.layout()
        layout.addWidget(self.canvas)
    
    def show_accuracy_plot(self, train_losses, train_accs, val_accs):
        self.figure.clear()
        ax1 = self.figure.add_subplot(121)
        ax1.plot(train_losses)
        ax1.set_title('Training Loss')
        ax1.grid(True, alpha=0.3)
        
        ax2 = self.figure.add_subplot(122)
        ax2.plot(train_accs, label='Train')
        ax2.plot(val_accs, label='Validation')
        ax2.set_title('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        self.figure.tight_layout()
        self.canvas.draw()

class ProbabilityChartCard(ModernCard):
    def __init__(self):
        super().__init__("📊 Probability Distribution")
        
        #  FIX 1: Force a minimum height so PyQt stops squishing the chart!
        self.setMinimumHeight(240) 
        
        self.figure = Figure(figsize=(5, 3), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("border: none; background: transparent;")
        
        self.ax = self.figure.add_subplot(111)
        
        layout = self.layout()
        layout.addWidget(self.canvas)
        
        self.update_chart(np.zeros(10), -1)

    def update_chart(self, probabilities, predicted_digit):
        self.ax.clear()
        digits = np.arange(10)
        
        colors = ['#10b981' if i == predicted_digit else '#93c5fd' for i in range(10)]
        
        #  FIX 2: Give 0% probabilities a tiny visual height (0.5) just so we can see them
        display_probs = [max(p, 0.5) for p in probabilities]
        
        #  FIX 3: Make the bars thicker (width=0.8 instead of 0.6)
        bars = self.ax.bar(digits, display_probs, color=colors, edgecolor='none', width=0.8, zorder=3)
        
        self.ax.set_ylim(0, 115)
        self.ax.set_xticks(digits)
        self.ax.set_xticklabels([str(d) for d in digits], fontsize=12, fontweight='bold', color='#374151')
        
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        self.ax.spines['left'].set_visible(False)
        self.ax.spines['bottom'].set_color('#e5e7eb')
        self.ax.set_yticks([]) 
        
        self.ax.grid(axis='y', linestyle='--', alpha=0.3, zorder=0)

        for i, bar in enumerate(bars):
            # Use the REAL probability for the text label, not our artificial visual bump
            actual_prob = probabilities[i] 
            if actual_prob >= 1.0: 
                self.ax.text(
                    bar.get_x() + bar.get_width() / 2., 
                    actual_prob + 3, # Lift the text slightly higher
                    f'{actual_prob:.0f}%',
                    ha='center', va='bottom', fontsize=10, fontweight='bold', color='#4b5563'
                )

        # FIX 4: Add padding so labels don't get cut off
        self.figure.tight_layout(pad=1.5)
        self.canvas.draw()

class WordPredictionWorker(QThread):
    prediction_done = pyqtSignal(str)

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):
        try:
            from word_predict import WordPredictor
            predictor = WordPredictor()
            text = predictor.predict(self.image_path)
            self.prediction_done.emit(text)
        except Exception as e:
            self.prediction_done.emit(f"Error: {str(e)}")

class WordRecognitionTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # ---- LEFT PANEL (Upload & Preview) ----
        left_panel = ModernCard(" Upload CAPTCHA / Word")
        left_layout = left_panel.layout()
        left_layout.setSpacing(15)

        self.image_preview = QLabel("No image selected")
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setMinimumHeight(300)
        self.image_preview.setStyleSheet("""
            border: 2px dashed #9ca3af;
            border-radius: 16px;
            background: #f9fafb;
            color: #6b7280;
            font-weight: bold;
            padding: 20px;
        """)
        left_layout.addWidget(self.image_preview)

        # Buttons row
        btn_layout = QHBoxLayout()
        self.upload_btn = QPushButton(" Select Image")
        self.upload_btn.setObjectName("actionBtn")
        self.upload_btn.clicked.connect(self.upload_image)

        self.scan_btn = QPushButton("Scan Word")
        self.scan_btn.setObjectName("actionBtn")
        self.scan_btn.clicked.connect(self.scan_word)
        self.scan_btn.setEnabled(False)

        btn_layout.addWidget(self.upload_btn)
        btn_layout.addWidget(self.scan_btn)
        left_layout.addLayout(btn_layout)

        self.status_label = QLabel(" Ready")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #6b7280; padding: 5px;")
        left_layout.addWidget(self.status_label)

        # ---- RIGHT PANEL (Results) ----
        right_panel = ModernCard(" Recognized Text")
        right_layout = right_panel.layout()

        self.result_label = QLabel("--")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("""
            font-size: 48px;
            font-weight: 800;
            color: #10b981;
            background: #ecfdf5;
            border-radius: 16px;
            padding: 40px;
            min-height: 200px;
        """)
        right_layout.addWidget(self.result_label)

        # Add panels to main layout (equal width)
        layout.addWidget(left_panel, 1)
        layout.addWidget(right_panel, 1)

        self.selected_image_path = None
        self.predictor = None   # lazy load – will be created in worker

    def upload_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Image File", "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_name:
            self.selected_image_path = file_name
            # Show preview
            pixmap = QPixmap(file_name)
            scaled = pixmap.scaled(
                self.image_preview.width() - 40,
                self.image_preview.height() - 40,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.image_preview.setPixmap(scaled)
            self.image_preview.setStyleSheet("border: 2px solid #10b981; background: white;")
            self.result_label.setText("--")
            self.result_label.setStyleSheet("font-size: 48px; font-weight: 800; color: #10b981; background: #ecfdf5;")
            self.status_label.setText("✅ Image loaded. Click 'Scan Word'.")
            self.scan_btn.setEnabled(True)

    def scan_word(self):
        if not self.selected_image_path:
            return

        self.scan_btn.setEnabled(False)
        self.upload_btn.setEnabled(False)
        self.status_label.setText(" Scanning with Tesseract...")
        self.result_label.setText("Processing...")
        self.result_label.setStyleSheet("color: #d97706; background: #fffbeb; font-size: 24px;")

        # Start worker thread
        self.worker = WordPredictionWorker(self.selected_image_path)
        self.worker.prediction_done.connect(self.on_prediction_done)
        self.worker.start()

    def on_prediction_done(self, result):
        self.scan_btn.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.status_label.setText(" Ready")

        if "Error" in result or "No text detected" in result:
            self.result_label.setText(result)
            self.result_label.setStyleSheet("color: #ef4444; background: #fef2f2; font-size: 24px;")
        else:
            self.result_label.setText(result)
            self.result_label.setStyleSheet("color: #10b981; background: #ecfdf5; font-size: 52px;")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(" Digit & Word Recognition")
        self.setGeometry(100, 100, 1400, 800)
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #f3f4f6, stop:1 #e5e7eb);
            }
        """)
        
        # --- Create a Scroll Area ---
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("""
            QScrollArea { border: none; background-color: transparent; }
            QScrollBar:vertical { border: none; background: #e5e7eb; width: 12px; border-radius: 6px; margin: 0px 2px 0px 2px; }
            QScrollBar::handle:vertical { background: #9ca3af; min-height: 30px; border-radius: 4px; }
            QScrollBar::handle:vertical:hover { background: #6b7280; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
        """)
        self.setCentralWidget(scroll_area)
        
        main_container = QWidget()
        scroll_area.setWidget(main_container)
        
        # Main layout now uses QVBoxLayout to hold the tabs
        main_layout = QVBoxLayout(main_container)
        main_layout.setContentsMargins(30, 30, 30, 30)
        
        # Initialize the Tab System
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet("""
            QTabWidget::pane { border: 0; }
            QTabBar::tab { 
                background: #e5e7eb; 
                padding: 12px 25px; 
                font-size: 16px; 
                font-weight: bold; 
                border-radius: 8px; 
                margin-right: 5px; 
                color: #4b5563;
            }
            QTabBar::tab:selected { 
                background: #3b82f6; 
                color: white; 
            }
            QTabBar::tab:hover:!selected {
                background: #d1d5db;
            }
        """)
        
        
        # TAB 1: MNIST DIGIT RECOGNITION (Your Existing UI)
       
        tab1_widget = QWidget()
        tab1_layout = QHBoxLayout(tab1_widget)
        tab1_layout.setContentsMargins(0, 20, 0, 0)
        
        # Left panel - Draw & Predict
        left_panel = ModernCard(" Draw & Predict")
        left_layout = left_panel.layout() 
        left_layout.setSpacing(20)
        
        self.canvas = DrawingCanvas()
        left_layout.addWidget(self.canvas, alignment=Qt.AlignCenter)
        
        # Buttons
        btn_layout = QHBoxLayout()
        self.clear_btn = QPushButton(" Clear")
        self.predict_btn = QPushButton(" Predict")
        
        self.clear_btn.setObjectName("actionBtn")
        self.predict_btn.setObjectName("actionBtn")
        
        self.clear_btn.clicked.connect(self.canvas.clear)
        self.predict_btn.clicked.connect(self.predict_digit)
        
        btn_layout.addWidget(self.clear_btn)
        btn_layout.addWidget(self.predict_btn)
        
        left_layout.addLayout(btn_layout)
        
        # Right panel
        right_panel = QVBoxLayout()
        right_panel.setSpacing(20)
        
        self.training_card = TrainingCard()
        self.training_card.training_finished.connect(self.on_training_complete)
        right_panel.addWidget(self.training_card, 1)
        
        self.prediction_card = PredictionCard()
        right_panel.addWidget(self.prediction_card, 1)
        
        self.prob_card = ProbabilityChartCard()
        right_panel.addWidget(self.prob_card, 1)
        
        self.history_card = HistoryCard()
        right_panel.addWidget(self.history_card, 1)
        
        # Add panels to Tab 1 layout
        tab1_layout.addWidget(left_panel, 1)
        tab1_layout.addLayout(right_panel, 1)
        
        
        # TAB 2: CAPTCHA / WORD SCANNER
        
        try:
            tab2_widget = WordRecognitionTab()
            tab2_widget.setContentsMargins(0, 20, 0, 0)
        except NameError:
            # Fallback just in case you haven't pasted the WordRecognitionTab class yet
            tab2_widget = QLabel("WordRecognitionTab class not found. Please add it to app.py!")
            tab2_widget.setAlignment(Qt.AlignCenter)
        
        # Add tabs to the tab widget
        self.tabs.addTab(tab1_widget, " MNIST Digit Recognition")
        self.tabs.addTab(tab2_widget, " CAPTCHA & Word Scanner")
        
        # Add the tab widget to the main layout
        main_layout.addWidget(self.tabs)
        
        # Global Button Styles
        self.setStyleSheet(self.styleSheet() + """
            QPushButton#actionBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #3b82f6, stop:1 #1d4ed8);
                color: white; border: none; border-radius: 12px; padding: 15px 30px;
                font-size: 16px; font-weight: 600; min-width: 120px;
            }
            QPushButton#actionBtn:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2563eb, stop:1 #1e40af); }
            QPushButton#clearBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #f59e0b, stop:1 #d97706);
                color: white; border: none; border-radius: 12px; padding: 15px 30px;
                font-size: 16px; font-weight: 600;
            }
        """)

    def predict_digit(self):
        image = self.canvas.get_image()
        if image:
            digit, confidence, probs = self.prediction_card.predictor.predict(image)
            self.prediction_card.show_prediction(digit, confidence)
            self.history_card.add_prediction(digit, confidence)
            self.prob_card.update_chart(probs, digit)
    
    def on_training_complete(self, results):
        self.training_card.training_complete(results)
        self.prediction_card.predictor = Predictor()

def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()