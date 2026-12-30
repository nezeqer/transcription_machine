import faulthandler
import multiprocessing
import os
import queue
import re
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageDraw

# Στο .exe χωρίς κονσόλα δεν υπάρχει stdout/stderr και η λήψη του μοντέλου κρασάρει
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

# Καταγραφή σφαλμάτων, και για κρασαρίσματα που κλείνουν ολόκληρη την εφαρμογή
LOG_PATH = os.path.join(os.path.expanduser("~"), "apomagnitofonisi_log.txt")
LOG = open(LOG_PATH, "a", encoding="utf-8")
faulthandler.enable(file=LOG, all_threads=True)


def log(message):
    LOG.write(time.strftime("%d/%m %H:%M:%S ") + message + "\n")
    LOG.flush()


MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"

# (ανοιχτό θέμα, σκούρο θέμα)
BG = ("#f4f5fb", "#0f1117")
CARD = ("#ffffff", "#181b24")
BORDER = ("#e3e5f0", "#272b38")
MUTED = ("#6b7080", "#9096a8")
TEXT = ("#1c1e27", "#eceef5")
ACCENT = ("#5b5bd6", "#6e6ade")
HOVER = ("#4a4ac4", "#5d59c9")
SOFT = ("#ececfb", "#24263a")


RATE = 16000


class Player:
    """Αναπαραγωγή από τη μνήμη, ώστε να πηγαίνουμε σε οποιοδήποτε σημείο."""

    def __init__(self):
        self.audio = None
        self.stream = None
        self.position = 0
        self.playing = False

    def load(self, audio):
        self.audio, self.position, self.playing = audio, 0, False

    def callback(self, out, frames, time, status):
        out.fill(0)
        if not self.playing or self.audio is None:
            return
        chunk = self.audio[self.position:self.position + frames]
        out[:len(chunk), 0] = chunk
        self.position += len(chunk)
        if self.position >= len(self.audio):
            self.playing = False

    def play(self):
        if self.audio is None:
            return
        if self.stream is None:
            log("Άνοιγμα συσκευής ήχου")
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=RATE, channels=1, dtype="float32",
                                          callback=self.callback)
            self.stream.start()
        if self.position >= len(self.audio):
            self.position = 0
        self.playing = True

    def seek(self, seconds):
        if self.audio is not None:
            self.position = max(0, min(int(seconds * RATE), len(self.audio)))


def clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def draw_icon(kind, color):
    """Ζωγραφίζει τα εικονίδια του player (play, pause, back, forward)."""
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def line(points, width=22):
        d.line(points, fill=color, width=width, joint="curve")
        for x, y in (points[0], points[-1]):
            r = width / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    if kind == "play":
        line([(80, 50), (205, 128), (80, 206), (80, 50), (205, 128)], 26)
        d.polygon([(80, 50), (205, 128), (80, 206)], fill=color)
    elif kind == "pause":
        for x in (65, 147):
            d.rounded_rectangle((x, 45, x + 44, 211), radius=18, fill=color)
    else:
        # Κύκλος με άνοιγμα και βέλος πάνω, όπως "5 δευτερόλεπτα πίσω"
        d.arc((17, 27, 239, 249), start=-90, end=225, fill=color, width=22)
        d.ellipse((39, 60, 61, 82), fill=color)
        line([(136, 8), (112, 38), (134, 68)])
        if kind == "forward":
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            d = ImageDraw.Draw(img)
        line([(152, 92), (112, 92), (105, 137)])
        line([(105, 137), (128, 130), (146, 135), (155, 151), (151, 170), (135, 180), (115, 179), (105, 171)])
    return img


def icon(kind, size, light, dark):
    return ctk.CTkImage(draw_icon(kind, light), draw_icon(kind, dark), size=(size, size))


# Μοντέλα αναγνώρισης ομιλητών, κατεβαίνουν την πρώτη φορά
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
SEGMENTATION = "sherpa-onnx-pyannote-segmentation-3-0"
MODELS_DIR = os.path.join(os.path.expanduser("~"), ".apomagnitofonisi")


def download(url, target):
    if not os.path.exists(target):
        urllib.request.urlretrieve(url, target + ".part")
        os.replace(target + ".part", target)


def find_speakers(audio, count, progress=None):
    """Επιστρέφει [(αρχή, τέλος, ομιλητής)]. count = -1 σημαίνει αυτόματα."""
    import sherpa_onnx as so
    os.makedirs(MODELS_DIR, exist_ok=True)
    archive = os.path.join(MODELS_DIR, SEGMENTATION + ".tar.bz2")
    segmentation = os.path.join(MODELS_DIR, SEGMENTATION, "model.onnx")
    embedding = os.path.join(MODELS_DIR, "titanet_small.onnx")
    if not os.path.exists(segmentation):
        download(RELEASES + "speaker-segmentation-models/" + SEGMENTATION + ".tar.bz2", archive)
        with tarfile.open(archive) as tar:
            tar.extractall(MODELS_DIR)
    download(RELEASES + "speaker-recongition-models/nemo_en_titanet_small.onnx", embedding)
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation)),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=embedding),
        clustering=so.FastClusteringConfig(num_clusters=count, threshold=0.8),
        min_duration_on=0.3, min_duration_off=0.5)
    def on_progress(done, total):
        if progress:
            progress(done / total)
        return 0

    engine = so.OfflineSpeakerDiarization(config)
    result = engine.process(audio, callback=on_progress).sort_by_start_time()
    return [(r.start, r.end, r.speaker) for r in result]


class Cancelled(BaseException):
    """Ο χρήστης πάτησε Ακύρωση."""


def speaker_process(audio, count, results):
    try:
        turns = find_speakers(audio, count, lambda p: results.put(("progress", p)))
        results.put(("turns", turns))
    except Exception:
        results.put(("failed", traceback.format_exc()))


def find_speakers_separately(audio, count, progress, cancel):
    """Σε ξεχωριστή διεργασία, για να μην παγώνει το παράθυρο."""
    results = multiprocessing.Queue()
    process = multiprocessing.Process(target=speaker_process, args=(audio, count, results), daemon=True)
    process.start()
    while True:
        if cancel.is_set():
            process.terminate()
            process.join()
            raise Cancelled
        alive = process.is_alive()
        try:
            kind, value = results.get(timeout=1)
        except queue.Empty:
            if alive:
                continue
            raise RuntimeError(f"Η διεργασία ομιλητών έκλεισε απότομα ({process.exitcode})")
        if kind == "progress":
            progress(value)
            continue
        process.join()
        if kind == "failed":
            raise RuntimeError(value)
        return value


def speaker_at(turns, start, end):
    """Ο ομιλητής με τη μεγαλύτερη επικάλυψη με το διάστημα, ή None."""
    totals = {}
    for a, b, who in turns:
        overlap = min(end, b) - max(start, a)
        if overlap > 0:
            totals[who] = totals.get(who, 0) + overlap
    return max(totals, key=totals.get) if totals else None


SENTENCE_END = (".", ";", "!", "?", "…", "·", "\u037e", "\u0387")


def split_by_speaker(segment, turns, previous=None):
    """Χωρίζει ένα κομμάτι σε προτάσεις και δίνει έναν ομιλητή σε κάθε πρόταση.

    previous: ο ομιλητής μιας πρότασης που έμεινε ανοιχτή στο προηγούμενο κομμάτι.
    """
    if not turns or not segment.words:
        return [(segment.start, None, segment.text.strip())]
    sentences = [[]]
    for word in segment.words:
        sentences[-1].append(word)
        if word.word.strip().endswith(SENTENCE_END):
            sentences.append([])
    parts = []
    for index, words in enumerate(filter(None, sentences)):
        # Ο ομιλητής που καλύπτει τον περισσότερο χρόνο της πρότασης
        totals = {}
        for word in words:
            who = speaker_at(turns, word.start, word.end)
            if who is not None:
                totals[who] = totals.get(who, 0) + word.end - word.start
        who = max(totals, key=totals.get) if totals else None
        # Σύντομη ουρά προηγούμενης πρότασης: μένει σε όποιον την ξεκίνησε
        if index == 0 and previous is not None and len(words) <= 8:
            who = previous
        text = "".join(word.word for word in words)
        if parts and who in (None, parts[-1][1]):
            parts[-1][2] += text
        else:
            parts.append([words[0].start, who, text])
    return [(start, who, text.strip()) for start, who, text in parts]


HELP = """Πώς δουλεύει
 
1. Πατήστε «Επιλογή ηχητικού» και διαλέξτε την ηχογράφηση. Το «Έναρξη» ενεργοποιείται μετά.
 
2. Αν θέλετε, γράψτε το θέμα και τα ονόματα που ακούγονται.
 
3. «Διάκριση ομιλητών»: σημειώνει πότε αλλάζει αυτός που μιλάει. Αν ξέρετε πόσοι είναι, διαλέξτε τον αριθμό.
 
4. Πατήστε «Έναρξη» και περιμένετε. Την πρώτη φορά χρειάζεται internet. Με το «Ακύρωση» σταματάτε τη διαδικασία.
 
5. Διορθώστε το κείμενο όπου χρειάζεται. Πατήστε πάνω σε έναν χρόνο για να ακούσετε εκείνο το σημείο. Με Ctrl+Space ξεκινά και σταματά ο ήχος.
 
6. Ονόματα: ανοίξτε τη «Διάκριση ομιλητών» και γράψτε τα με τη σειρά που πρωτομιλάνε. Αν βγουν ανάποδα, διορθώστε τα πεδία μετά και πατήστε «Εφαρμογή ονομάτων».
 
7. Πατήστε «Αποθήκευση» ή «Αντιγραφή». Το κείμενο βγαίνει ενιαίο. Αν τσεκάρετε το «Με χρόνους», βγαίνει γραμμή γραμμή με τους χρόνους.
 
Το κείμενο αποθηκεύεται και αυτόματα, σε αρχείο με τη λέξη «αυτόματο» δίπλα στο ηχητικό.
Η αναγνώριση λέξεων και ομιλητών μπορεί να κάνει λάθη.
"""


def label_pattern(names):
    """Βρίσκει την ετικέτα ομιλητή στην αρχή μιας γραμμής (με ή χωρίς χρόνο)."""
    options = [r"Ομιλητής \d+"] + [re.escape(n) for n in names]
    return re.compile(r"^((?:\[\d+:\d\d\]\s*)?)(" + "|".join(options) + r"):(.*)$")


WORD_FONT = "Calibri"  # π.χ. "Georgia", "Arial", "Times New Roman"
WORD_SIZE = 12


def join_lines(text, names=()):
    """Ενώνει τις γραμμές σε συνεχόμενο κείμενο. Νέα παράγραφος μόνο σε νέο ομιλητή ή κενή γραμμή."""
    pattern, paragraphs, current = label_pattern(names), [], []
    for line in text.split("\n"):
        line = re.sub(r"^\[\d+:\d\d\]\s*", "", line).strip()
        if current and (not line or pattern.match(line)):
            paragraphs.append(" ".join(current))
            current = []
        if line:
            current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)


def export_docx(path, title, text, names=()):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt
    document = Document()
    for style_name in ("Normal", "Heading 1"):
        style = document.styles[style_name]
        style.font.name = WORD_FONT
        # Οι τίτλοι έχουν γραμματοσειρά "θέματος" που υπερισχύει, τη σβήνουμε
        fonts = style.element.rPr.rFonts
        for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(attribute), None)
    document.styles["Normal"].font.size = Pt(WORD_SIZE)
    document.styles["Normal"].paragraph_format.line_spacing = 1.15
    document.add_heading(title, level=1)
    for line in text.split("\n"):
        paragraph = document.add_paragraph()
        match = label_pattern(names).match(line)
        if match:
            paragraph.add_run(match[1])
            paragraph.add_run(match[2] + ":").bold = True
            paragraph.add_run(match[3])
        else:
            paragraph.add_run(line)
    document.save(path)


def export_pdf(path, title, text):
    from fpdf import FPDF
    # Χρειάζεται γραμματοσειρά με ελληνικά, τα Windows έχουν την Arial
    fonts = [os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts", "arial.ttf"),
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    font = next((f for f in fonts if os.path.exists(f)), None)
    if font is None:
        raise RuntimeError("Δεν βρέθηκε γραμματοσειρά με ελληνικά. Αποθηκεύστε σε Word.")
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.add_font("greek", "", font, uni=True)
    pdf.set_font("greek", size=15)
    pdf.multi_cell(0, 8, title)
    pdf.ln(4)
    pdf.set_font("greek", size=11)
    for line in text.split("\n"):
        pdf.set_x(pdf.l_margin)
        if line.strip():
            pdf.multi_cell(0, 6, line)
        else:
            pdf.ln(4)
    pdf.output(path)


class App:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.path = None
        self.busy = False
        self.names = []  # ονόματα που έδωσε ο χρήστης στους ομιλητές
        self.cancel = threading.Event()
        self.autosave_path = None
        self.autosaved = ""
        self.player = Player()
        self.messages = queue.Queue()
        root.title("Απομαγνητοφώνηση")
        root.geometry("1000x800")
        root.minsize(900, 700)
        root.configure(fg_color=BG)
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(2, weight=1)

        # Κεφαλίδα
        header = ctk.CTkFrame(root, fg_color=ACCENT, corner_radius=18)
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(24, 12))
        header.grid_columnconfigure(0, weight=1)
        title = ctk.CTkFrame(header, fg_color="transparent")
        title.grid(row=0, column=0, sticky="w", padx=22, pady=18)
        ctk.CTkLabel(title, text="🎙  Απομαγνητοφώνηση", text_color="white",
                     font=self.font(28, "bold")).pack(side="left")
        ctk.CTkButton(title, text="?", width=32, height=32, corner_radius=16, fg_color="white",
                      hover_color="#dcdcff", text_color="#4a4ac4", font=self.font(18, "bold"),
                      command=self.show_help).pack(side="left", padx=14)
        self.help_window = None
        self.theme = ctk.CTkSwitch(header, text="Σκούρο θέμα", text_color="white",
                                   progress_color="#2f2f8f", command=self.toggle_theme)
        self.theme.grid(row=0, column=1, padx=22)
        if ctk.get_appearance_mode() == "Dark":
            self.theme.select()

        # Βήματα
        steps = ctk.CTkFrame(root, fg_color="transparent")
        steps.grid(row=1, column=0, pady=(0, 12))
        self.step_buttons = []
        for i, name in enumerate(("1  Αρχείο", "2  Ρυθμίσεις", "3  Κείμενο")):
            button = self.button(steps, name, lambda n=i: self.show_page(n), primary=False)
            button.configure(width=170)
            button.grid(row=0, column=i, padx=8)
            self.step_buttons.append(button)

        self.pages = []
        for i in range(3):
            page = ctk.CTkFrame(root, fg_color="transparent")
            page.grid(row=2, column=0, sticky="nsew")
            page.grid_columnconfigure(0, weight=1)
            self.pages.append(page)

        # Σελίδα 1: αρχείο
        card = self.card(0, parent=self.pages[0])
        card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(card, text="Διαλέξτε την ηχογράφηση", text_color=TEXT,
                     font=self.font(24, "bold")).grid(row=2, column=0, pady=(30, 8))
        self.file_label = ctk.CTkLabel(card, text="Δεν έχει επιλεγεί αρχείο", text_color=TEXT,
                                       font=self.font(15, "bold"))
        self.file_label.grid(row=3, column=0, padx=20)
        self.file_info = ctk.CTkLabel(card, text="WAV, MP3, M4A, OGG, FLAC, MP4", text_color=MUTED,
                                      font=self.font(13))
        self.file_info.grid(row=4, column=0, padx=20)
        self.choose_btn = self.button(card, "📂  Επιλογή ηχητικού", self.choose)
        self.choose_btn.grid(row=5, column=0, pady=20)
        self.next_btn = self.button(card, "Επόμενο  →", lambda: self.show_page(1), primary=False)
        self.next_btn.grid(row=6, column=0, sticky="e", padx=24, pady=(10, 24))

        # Σελίδα 2: ρυθμίσεις
        speakers = self.card(0, parent=self.pages[1])
        speakers.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(speakers, text="Πείτε μας για την εκπομπή", text_color=TEXT,
                     font=self.font(24, "bold")).grid(row=0, column=0, sticky="w", padx=20, pady=(24, 12))
        self.prompt = ctk.CTkEntry(speakers, height=42, corner_radius=10, border_color=BORDER,
                                   font=self.font(14),
                                   placeholder_text="Θέμα συζήτησης και ονόματα (προαιρετικό)")
        self.prompt.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 14))
        nav = ctk.CTkFrame(speakers, fg_color="transparent")
        nav.grid(row=4, column=0, sticky="ew", padx=20, pady=(10, 24))
        self.button(nav, "←  Πίσω", lambda: self.show_page(0), primary=False).pack(side="left")
        self.go_btn = self.button(nav, "▶  Έναρξη", self.begin)
        self.go_btn.pack(side="right")

        self.diarize = ctk.CTkSwitch(speakers, text="Διάκριση ομιλητών", progress_color=ACCENT,
                                     text_color=TEXT, font=self.font(13), command=self.toggle_speakers)
        self.diarize.grid(row=2, column=0, sticky="w", padx=20, pady=(0, 14))

        self.options = ctk.CTkFrame(speakers, fg_color="transparent")
        self.options.grid(row=3, column=0, sticky="w", padx=20, pady=(0, 14))
        ctk.CTkLabel(self.options, text="Πόσοι μιλάνε;", text_color=MUTED, font=self.font(13)).grid(
            row=0, column=0, sticky="w")
        self.count = ctk.CTkOptionMenu(self.options, width=130, fg_color=SOFT, button_color=ACCENT,
                                       button_hover_color=HOVER, text_color=TEXT,
                                       values=["Αυτόματα", "1", "2", "3", "4", "5"],
                                       command=lambda value: self.show_name_fields())
        self.count.grid(row=0, column=1, sticky="w")
        self.fields = ctk.CTkFrame(self.options, fg_color="transparent")
        self.fields.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.entries = []
        self.names_btn = self.button(self.options, "Εφαρμογή ονομάτων", self.apply_names_fields,
                                     primary=False)
        self.names_btn.configure(height=30, state="disabled")
        self.names_btn.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.show_name_fields()
        self.options.grid_remove()

        # Έναρξη και πρόοδος
        run = self.card(0, parent=self.pages[2])
        self.pages[2].grid_rowconfigure(1, weight=1)
        run.grid_columnconfigure(1, weight=1)
        self.start_btn = self.button(run, "▶  Έναρξη", self.start)
        self.start_btn.grid(row=0, column=0, rowspan=2, padx=20, pady=16)
        self.status = ctk.CTkLabel(run, text="Διαλέξτε πρώτα ένα ηχητικό", anchor="w",
                                   text_color=MUTED, font=self.font(13))
        self.status.grid(row=0, column=1, sticky="ew", pady=(12, 0))
        self.percent = ctk.CTkLabel(run, text="0%", text_color=TEXT, font=self.font(16, "bold"))
        self.percent.grid(row=0, column=2, padx=20, pady=(12, 0))
        self.progress = ctk.CTkProgressBar(run, height=10, progress_color=ACCENT, fg_color=SOFT)
        self.progress.grid(row=1, column=1, columnspan=2, sticky="ew", padx=(0, 20), pady=(0, 14))
        self.progress.set(0)

        # Κείμενο
        result = self.card(1, sticky="nsew", bottom=24, parent=self.pages[2])
        result.grid_columnconfigure(0, weight=1)
        result.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(result, text="Κείμενο", text_color=TEXT, font=self.font(16, "bold")).grid(
            row=0, column=0, sticky="w", padx=20, pady=(14, 8))
        self.times = ctk.CTkCheckBox(result, text="Με χρόνους", fg_color=ACCENT, hover_color=HOVER,
                                     text_color=TEXT, font=self.font(13))
        self.times.grid(row=0, column=1, padx=(0, 16), pady=(14, 8))
        self.copy_btn = self.button(result, "📋  Αντιγραφή", self.copy, primary=False)
        self.copy_btn.grid(row=0, column=2, pady=(14, 8))
        self.save_btn = self.button(result, "💾  Αποθήκευση", self.save)
        self.save_btn.grid(row=0, column=3, padx=(10, 20), pady=(14, 8))
        self.text = ctk.CTkTextbox(result, wrap="word", corner_radius=10, fg_color=BG,
                                   text_color=TEXT, font=self.font(15))
        self.text.grid(row=1, column=0, columnspan=4, sticky="nsew", padx=20, pady=(0, 10))
        # Οι χρόνοι γίνονται κουμπιά
        self.text.tag_config("time", foreground="#8b87f0", underline=True)
        self.text.tag_bind("time", "<Button-1>", self.jump)
        self.text.tag_bind("time", "<Enter>", lambda e: self.text.configure(cursor="hand2"))
        self.text.tag_bind("time", "<Leave>", lambda e: self.text.configure(cursor="xterm"))

        # Player
        bar = ctk.CTkFrame(result, fg_color=SOFT, corner_radius=12)
        bar.grid(row=2, column=0, columnspan=4, sticky="ew", padx=20, pady=(0, 16))
        bar.grid_columnconfigure(3, weight=1)
        self.icons = {
            "play": icon("play", 20, "white", "white"),
            "pause": icon("pause", 20, "white", "white"),
            "back": icon("back", 28, "#1c1e27", "#eceef5"),
            "forward": icon("forward", 28, "#1c1e27", "#eceef5")}
        self.back_btn = self.button(bar, "", lambda: self.skip(-5), primary=False)
        self.play_btn = self.button(bar, "", self.toggle_play)
        self.forward_btn = self.button(bar, "", lambda: self.skip(5), primary=False)
        for column, (button, name) in enumerate(((self.back_btn, "back"), (self.play_btn, "play"),
                                                 (self.forward_btn, "forward"))):
            button.configure(image=self.icons[name], width=46, height=46, corner_radius=23,
                             state="disabled")
            button.grid(row=0, column=column, padx=(10 if column == 0 else 4, 4), pady=10)
        self.playing_icon = False
        self.slider = ctk.CTkSlider(bar, from_=0, to=1, command=self.slide, progress_color=ACCENT,
                                    button_color=ACCENT, button_hover_color=HOVER)
        self.slider.set(0)
        self.slider.grid(row=0, column=3, sticky="ew", padx=10)
        self.time_label = ctk.CTkLabel(bar, text="00:00 / 00:00", text_color=TEXT, font=self.font(13))
        self.time_label.grid(row=0, column=4, padx=(4, 14))
        root.bind("<Control-space>", lambda e: self.toggle_play())

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.report_error
        self.set_busy(False)
        self.show_page(0)
        self.poll()
        self.autosave_loop()

    def font(self, size, weight="normal"):
        return ctk.CTkFont("Segoe UI", size, weight)

    def card(self, row, sticky="ew", bottom=12, parent=None):
        frame = ctk.CTkFrame(parent or self.root, fg_color=CARD, border_color=BORDER, border_width=1,
                             corner_radius=16)
        frame.grid(row=row, column=0, sticky=sticky, padx=24, pady=(0, bottom))
        return frame

    def button(self, parent, text, command, primary=True):
        return ctk.CTkButton(parent, text=text, command=command, height=42, corner_radius=10,
                             font=self.font(14, "bold"),
                             fg_color=ACCENT if primary else SOFT,
                             hover_color=HOVER if primary else BORDER,
                             text_color="white" if primary else TEXT)

    def show_page(self, number):
        if number and not self.path:
            return
        self.page = number
        for i, page in enumerate(self.pages):
            if i == number:
                page.grid()
            else:
                page.grid_remove()
        for i, button in enumerate(self.step_buttons):
            button.configure(fg_color=ACCENT if i == number else SOFT,
                             text_color="white" if i == number else TEXT,
                             hover_color=HOVER if i == number else BORDER)

    def begin(self):
        self.start()
        if self.busy:
            self.show_page(2)

    def toggle_theme(self):
        ctk.set_appearance_mode("dark" if self.theme.get() else "light")

    def set_busy(self, busy):
        self.busy = busy
        has_text = bool(self.text.get("1.0", "end").strip())
        ready = "normal" if self.path else "disabled"
        self.next_btn.configure(state=ready)
        self.go_btn.configure(state=ready if not busy else "disabled")
        for button in self.step_buttons[1:]:
            button.configure(state=ready)
        self.choose_btn.configure(state="disabled" if busy else "normal")
        if busy:
            self.start_btn.configure(text="✕  Ακύρωση", command=self.stop, state="normal")
        else:
            self.start_btn.configure(text="▶  Έναρξη", command=self.start,
                                     state="normal" if self.path else "disabled")
        for button in (self.save_btn, self.copy_btn):
            button.configure(state="normal" if has_text and not busy else "disabled")
        self.names_btn.configure(state="normal" if self.names and has_text and not busy else "disabled")

    def choose(self):
        path = filedialog.askopenfilename(
            filetypes=[("Ηχητικά", "*.wav *.mp3 *.m4a *.ogg *.flac *.mp4"), ("Όλα", "*.*")])
        if path:
            self.path = path
            self.file_label.configure(text=os.path.basename(path))
            self.file_info.configure(text=f"{os.path.getsize(path) / 1024 ** 2:.1f} MB")
            self.status.configure(text="Έτοιμο για έναρξη")
            self.set_busy(False)
            self.player.load(None)
            for button in (self.back_btn, self.play_btn, self.forward_btn):
                button.configure(state="disabled")
            threading.Thread(target=self.load_audio, args=(path,), daemon=True).start()

    def load_audio(self, path):
        try:
            log("Φόρτωση ήχου για τον player")
            from faster_whisper.audio import decode_audio
            self.messages.put(("audio", (path, decode_audio(path, sampling_rate=RATE))))
            log("Ο ήχος φορτώθηκε")
        except Exception as error:
            log(traceback.format_exc())
            self.messages.put(("audio_error", str(error)))

    def toggle_play(self):
        if self.player.playing:
            self.player.playing = False
            return
        try:
            self.player.play()
        except Exception as error:
            messagebox.showerror("Σφάλμα ήχου", str(error))

    def skip(self, seconds):
        self.player.seek(self.player.position / RATE + seconds)

    def slide(self, value):
        if self.player.audio is not None:
            self.player.seek(value * len(self.player.audio) / RATE)

    def jump(self, event):
        match = re.match(r"\[(\d+):(\d\d)\]", self.text.get("current linestart", "current lineend"))
        if match and self.player.audio is not None:
            self.player.seek(int(match[1]) * 60 + int(match[2]))
            if not self.player.playing:
                self.toggle_play()
        return "break"

    def update_player(self):
        audio = self.player.audio
        total = 0 if audio is None else len(audio)
        self.slider.set(self.player.position / total if total else 0)
        self.time_label.configure(text=f"{clock(self.player.position / RATE)} / {clock(total / RATE)}")
        if self.player.playing != self.playing_icon:
            self.playing_icon = self.player.playing
            self.play_btn.configure(image=self.icons["pause" if self.playing_icon else "play"])

    def start(self):
        if self.text.get("1.0", "end").strip() and not messagebox.askyesno(
                "Προσοχή", "Το υπάρχον κείμενο θα σβηστεί. Συνέχεια;"):
            return
        self.autosave()  # κρατάμε τις τελευταίες διορθώσεις του προηγούμενου
        self.text.delete("1.0", "end")
        self.autosave_path = self.new_autosave_path()
        self.autosaved = ""
        self.cancel.clear()
        self.names = []
        self.show_progress(0)
        self.set_busy(True)
        count = self.count.get()
        speakers = (int(count) if count.isdigit() else -1) if self.diarize.get() else None
        args = (self.path, self.prompt.get().strip() or None, speakers, self.typed_names())
        threading.Thread(target=self.work, args=args, daemon=True).start()

    def work(self, path, prompt, speakers, typed):
        # Τρέχει στο παρασκήνιο, μιλάει με το παράθυρο μόνο μέσω της ουράς
        try:
            if self.model is None:
                self.messages.put(("status", "Φόρτωση μοντέλου (την πρώτη φορά θέλει internet και ώρα)..."))
                from faster_whisper import WhisperModel
                log("Φόρτωση μοντέλου Whisper")
                self.model = WhisperModel(MODEL, device="cpu", compute_type="int8")
            self.check_cancel()
            turns, warning = [], ""
            if speakers is not None:
                self.messages.put(("status", "Αναγνώριση ομιλητών (θα πάρει λίγη ώρα)..."))
                try:
                    log("Αναγνώριση ομιλητών")
                    from faster_whisper.audio import decode_audio
                    turns = find_speakers_separately(
                        decode_audio(path, sampling_rate=RATE), speakers,
                        lambda p: self.messages.put(("progress", p)), self.cancel)
                except Exception:
                    log(traceback.format_exc())
                    warning = " Η διάκριση ομιλητών απέτυχε."
            self.messages.put(("progress", 0))
            self.messages.put(("status", "Απομαγνητοφώνηση..."))
            log("Απομαγνητοφώνηση")
            self.check_cancel()
            segments, info = self.model.transcribe(
                path, language="el", beam_size=5, vad_filter=True, initial_prompt=prompt,
                word_timestamps=bool(turns))
            names, last, unfinished = {}, None, False
            for seg in segments:
                self.check_cancel()
                for start, who, text in split_by_speaker(seg, turns, last if unfinished else None):
                    unfinished = not text.endswith(SENTENCE_END)
                    label = ""
                    if who is not None and who != last:
                        if who not in names:
                            number = len(names)
                            name = typed[number] if number < len(typed) else ""
                            names[who] = name or f"Ομιλητής {number + 1}"
                            self.messages.put(("speaker", names[who]))
                        label = f"{names[who]}: "
                        if last is not None:
                            self.messages.put(("gap", None))
                        last = who
                    self.messages.put(("line", f"[{clock(start)}]  {label}{text}\n"))
                self.messages.put(("progress", seg.end / info.duration))
            self.messages.put(("done", "✓ Τελείωσε. Ελέγξτε το κείμενο και αποθηκεύστε." + warning))
        except Cancelled:
            log("Ακυρώθηκε")
            self.messages.put(("cancelled", None))
        except Exception as error:
            log(traceback.format_exc())
            self.messages.put(("error", str(error)))

    def report_error(self, kind, error, trace):
        details = "".join(traceback.format_exception(kind, error, trace))
        log(details)
        print(details, file=sys.stderr)
        messagebox.showerror("Σφάλμα", f"{kind.__name__}: {error}")

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled

    def stop(self):
        if messagebox.askyesno("Ακύρωση", "Να σταματήσει η απομαγνητοφώνηση;") and self.busy:
            self.cancel.set()
            self.start_btn.configure(state="disabled")
            self.status.configure(text="Ακυρώνεται... (μπορεί να πάρει λίγο)")

    def new_autosave_path(self):
        folder, filename = os.path.split(self.path)
        # Τα ελληνικά μένουν έξω από το strftime, που στα Windows σκάει με αυτά
        name = os.path.splitext(filename)[0] + "_αυτόματο_" + time.strftime("%d-%m_%H-%M-%S") + ".txt"
        if not os.access(folder or ".", os.W_OK):
            folder = os.path.expanduser("~")
        return os.path.join(folder, name)

    def autosave(self):
        if not self.autosave_path:
            return
        text = self.output_text()
        if text == self.autosaved or not text.strip():
            return
        try:
            with open(self.autosave_path, "w", encoding="utf-8-sig") as f:
                f.write(text)
            self.autosaved = text
        except OSError:
            log(traceback.format_exc())
            # Ο φάκελος δεν δέχεται εγγραφή, δοκιμάζουμε στον φάκελο του χρήστη
            self.autosave_path = os.path.join(os.path.expanduser("~"),
                                              os.path.basename(self.autosave_path))

    def remove_autosave(self, saved):
        """Το αυτόματο αντίγραφο δεν χρειάζεται πια. Θα ξαναγραφτεί αν αλλάξει το κείμενο."""
        path = self.autosave_path
        if not path or os.path.abspath(path) == os.path.abspath(saved):
            return
        try:
            if os.path.exists(path):
                os.remove(path)
            self.autosaved = self.output_text()
        except OSError:
            log(traceback.format_exc())

    def autosave_loop(self):
        self.autosave()
        self.root.after(3000, self.autosave_loop)

    def close(self):
        if self.busy and not messagebox.askyesno(
                "Έξοδος", "Η απομαγνητοφώνηση δεν τελείωσε. Να κλείσει η εφαρμογή;"):
            return
        self.cancel.set()
        self.autosave()
        self.root.destroy()

    def show_progress(self, value):
        value = min(value, 1)
        self.progress.set(value)
        self.percent.configure(text=f"{int(value * 100)}%")

    def poll(self):
        while not self.messages.empty():
            kind, value = self.messages.get()
            if kind == "status":
                self.status.configure(text=value)
            elif kind == "speaker":
                self.names.append(value)
            elif kind == "gap":
                self.text.insert("end", "\n")
            elif kind == "line":
                stamp, _, rest = value.partition("  ")
                self.text.insert("end", stamp, "time")
                self.text.insert("end", "  " + rest)
                self.text.see("end")
            elif kind == "progress":
                self.show_progress(value)
            elif kind == "cancelled":
                self.show_progress(0)
                self.status.configure(text="Ακυρώθηκε. Όσο κείμενο βγήκε παραμένει.")
                self.set_busy(False)
                self.autosave()
            elif kind == "done":
                self.show_progress(1)
                self.status.configure(text=value)
                self.set_busy(False)
                if self.names and self.count.get() == "Αυτόματα":
                    self.show_name_fields(len(self.names))
            elif kind == "audio":
                path, audio = value
                if path == self.path:
                    self.player.load(audio)
                    for button in (self.back_btn, self.play_btn, self.forward_btn):
                        button.configure(state="normal")
            elif kind == "audio_error":
                messagebox.showerror("Σφάλμα ήχου", value)
            else:
                self.status.configure(text="Κάτι πήγε στραβά.")
                self.set_busy(False)
                messagebox.showerror("Σφάλμα", value)
        self.update_player()
        self.root.after(200, self.poll)

    def output_text(self):
        text = self.text.get("1.0", "end-1c")
        # Με χρόνους μένει γραμμή γραμμή, χωρίς χρόνους γίνεται ενιαίο
        return text if self.times.get() else join_lines(text, self.names)

    def show_help(self):
        if self.help_window is not None and self.help_window.winfo_exists():
            self.help_window.focus()
            return
        window = self.help_window = ctk.CTkToplevel(self.root)
        window.title("Οδηγίες")
        window.geometry("560x520")
        window.transient(self.root)
        box = ctk.CTkTextbox(window, wrap="word", font=self.font(14), corner_radius=0)
        box.pack(fill="both", expand=True)
        box.insert("end", HELP)
        box.configure(state="disabled")

    def toggle_speakers(self):
        if self.diarize.get():
            self.options.grid()
        else:
            self.options.grid_remove()

    def show_name_fields(self, count=None):
        """Ένα πεδίο ονόματος για κάθε ομιλητή, κρατώντας ό,τι έχει ήδη γραφτεί."""
        typed = [entry.get() for entry in self.entries]
        if count is None:
            chosen = self.count.get()
            count = int(chosen) if chosen.isdigit() else max(2, len(self.names))
        for entry in self.entries:
            entry.destroy()
        self.entries = []
        for i in range(count):
            entry = ctk.CTkEntry(self.fields, width=180, font=self.font(13), border_color=BORDER,
                                 placeholder_text=f"Όνομα ομιλητή {i + 1}")
            entry.grid(row=i // 2, column=i % 2, padx=(0, 8), pady=3)
            if i < len(typed) and typed[i]:
                entry.insert(0, typed[i])
            self.entries.append(entry)

    def typed_names(self):
        return [entry.get().strip() for entry in self.entries]

    def apply_names_fields(self):
        typed = self.typed_names()
        mapping = {}
        for i, old in enumerate(self.names):
            new = typed[i] if i < len(typed) else ""
            mapping[old] = new or f"Ομιλητής {i + 1}"
        if len(set(mapping.values())) < len(mapping):
            messagebox.showwarning("Ονόματα", "Δύο ομιλητές δεν μπορούν να έχουν το ίδιο όνομα.")
            return
        self.apply_names(mapping)
        self.status.configure(text="✓ Τα ονόματα άλλαξαν")

    def apply_names(self, mapping):
        pattern = label_pattern(self.names)
        lines = self.text.get("1.0", "end-1c").split("\n")
        for number, line in enumerate(lines, 1):
            match = pattern.match(line)
            if match and match[2] in mapping:
                start, end = f"{number}.{match.start(2)}", f"{number}.{match.end(2)}"
                self.text.delete(start, end)
                self.text.insert(start, mapping[match[2]])
        self.names = list(mapping.values())

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.output_text())
        self.status.configure(text="✓ Το κείμενο αντιγράφηκε")

    def save(self):
        name = os.path.splitext(os.path.basename(self.path))[0]
        target = filedialog.asksaveasfilename(
            initialdir=os.path.dirname(self.path), initialfile=name, defaultextension=".docx",
            filetypes=[("Word", "*.docx"), ("PDF", "*.pdf"), ("Απλό κείμενο", "*.txt")])
        if target:
            kind = os.path.splitext(target)[1].lower()
            if kind == ".docx":
                export_docx(target, name, self.output_text(), self.names)
            elif kind == ".pdf":
                export_pdf(target, name, self.output_text())
            else:
                with open(target, "w", encoding="utf-8-sig") as f:
                    f.write(self.output_text())
            self.remove_autosave(target)
            self.status.configure(text="✓ Αποθηκεύτηκε: " + os.path.basename(target))


if __name__ == "__main__":
    multiprocessing.freeze_support()  # απαραίτητο για το .exe
    log("--- Εκκίνηση ---")
    ctk.set_appearance_mode("system")
    window = ctk.CTk()
    App(window)
    window.mainloop()

