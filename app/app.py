"""Material Design GUI application for recording audio and extracting topics."""

import logging
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import ttkbootstrap as ttk
    from ttkbootstrap.constants import *
    MATERIAL_THEME = True
except ImportError:
    from tkinter import ttk
    MATERIAL_THEME = False
    print("Note: Install ttkbootstrap for Material Design theme: pip install ttkbootstrap")

from app.audio_recorder import AudioRecorder
from pipeline.config import PipelineConfig
from pipeline.pipeline import STTTopicPipeline
from app.streaming_transcriber import StreamingTranscriber


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class STTTopicApp:
    """Material Design GUI application for speech-to-text topic modeling."""

    def __init__(self, root):
        """Initialize the application."""
        self.root = root
        self.root.title("Speech-to-Text Topic Modeling")
        self.root.geometry("900x800")
        
        # Set Material Design theme if available
        if MATERIAL_THEME:
            self.style = ttk.Style("cosmo")  # Material-inspired theme
        
        # Initialize components
        self.recorder = AudioRecorder(sample_rate=16000)
        self.pipeline: STTTopicPipeline | None = None
        self.streaming_transcriber: StreamingTranscriber | None = None
        self.is_recording = False
        self.is_streaming = False
        self.recorded_audio = None
        self.temp_audio_path = None
        self.streaming_text = ""

        # Setup UI
        self.setup_ui()

        # Initialize pipeline in background
        self.root.after(100, self.initialize_pipeline)


    """*************************************************************"""
    """Initial UI setup functions beginning here until next comment section"""
    """*************************************************************"""

    def setup_ui(self):
        """Setup the Material Design user interface."""
        # Main container with padding
        main_container = ttk.Frame(self.root, padding=20)
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Header section with Material Design card
        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Title with Material typography
        title_label = ttk.Label(
            header_frame,
            text="Speech-to-Text Topic Modeling",
            font=("Segoe UI", 24, "bold"),
            bootstyle="primary" if MATERIAL_THEME else None
        )
        title_label.pack()
        
        subtitle_label = ttk.Label(
            header_frame,
            text="Advanced audio transcription with AI-powered topic extraction",
            font=("Segoe UI", 10),
            bootstyle="secondary" if MATERIAL_THEME else None
        )
        subtitle_label.pack(pady=(5, 0))

        # Status card
        status_card = ttk.Labelframe(
            main_container,
            text="System Status",
            padding=15,
            bootstyle="info" if MATERIAL_THEME else None
        )
        status_card.pack(fill=tk.X, pady=(0, 15))

        status_inner = ttk.Frame(status_card)
        status_inner.pack(fill=tk.X)
        
        ttk.Label(
            status_inner,
            text="Status:",
            font=("Segoe UI", 10, "bold")
        ).pack(side=tk.LEFT)
        
        self.status_label = ttk.Label(
            status_inner,
            text="Initializing...",
            font=("Segoe UI", 10),
            bootstyle="warning" if MATERIAL_THEME else None
        )
        self.status_label.pack(side=tk.LEFT, padx=10)

        # Recording controls card
        control_card = ttk.Labelframe(
            main_container,
            text="Recording Controls",
            padding=20,
            bootstyle="primary" if MATERIAL_THEME else None
        )
        control_card.pack(fill=tk.X, pady=(0, 15))
        
        # Mode selector with modern radio buttons
        mode_frame = ttk.Frame(control_card)
        mode_frame.pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(
            mode_frame,
            text="Recording Mode:",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor=tk.W, pady=(0, 8))
        
        self.mode_var = tk.StringVar(value="fixed")
        
        mode_buttons_frame = ttk.Frame(mode_frame)
        mode_buttons_frame.pack(fill=tk.X)
        
        ttk.Radiobutton(
            mode_buttons_frame,
            text="📹 Fixed Duration",
            variable=self.mode_var,
            value="fixed",
            command=self.update_mode_ui,
            bootstyle="primary-toolbutton" if MATERIAL_THEME else None
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Radiobutton(
            mode_buttons_frame,
            text="Real-Time Streaming",
            variable=self.mode_var,
            value="streaming",
            command=self.update_mode_ui,
            bootstyle="danger-toolbutton" if MATERIAL_THEME else None
        ).pack(side=tk.LEFT)

        # Duration slider (for fixed duration mode)
        transcriber_frame = ttk.Frame(control_card)
        transcriber_frame.pack(fill=tk.X, pady=(0, 15))

        ttk.Label(
            transcriber_frame,
            text="Transcription Engine:",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor=tk.W, pady=(0, 8))
        
        self.transcriber_var = tk.StringVar(value="faster-whisper")
        
        trans_buttons_frame = ttk.Frame(transcriber_frame)
        trans_buttons_frame.pack(fill=tk.X)
        
        ttk.Radiobutton(
            trans_buttons_frame,
            text="Faster Whisper (Recommended)",
            variable=self.transcriber_var,
            value="faster-whisper",
            bootstyle="success-toolbutton" if MATERIAL_THEME else None
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Radiobutton(
            trans_buttons_frame,
            text="OpenAI Whisper (Original)",
            variable=self.transcriber_var,
            value="whisper",
            bootstyle="info-toolbutton" if MATERIAL_THEME else None
        ).pack(side=tk.LEFT)
        
        # Duration slider with modern styling
        duration_frame = ttk.Frame(control_card)
        duration_frame.pack(fill=tk.X, pady=(0, 20))

        duration_label_frame = ttk.Frame(duration_frame)
        duration_label_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Label(
            duration_label_frame,
            text="Recording Duration:",
            font=("Segoe UI", 10, "bold")
        ).pack(side=tk.LEFT)
        
        self.duration_var = tk.IntVar(value=30)
        self.duration_value_label = ttk.Label(
            duration_label_frame,
            text="30 seconds",
            font=("Segoe UI", 10),
            bootstyle="secondary" if MATERIAL_THEME else None
        )
        self.duration_value_label.pack(side=tk.RIGHT)
        
        if MATERIAL_THEME:
            duration_scale = ttk.Scale(
                duration_frame,
                from_=5,
                to=300,
                variable=self.duration_var,
                orient=tk.HORIZONTAL,
                command=self.update_duration_label,
                bootstyle="primary"
            )
        else:
            duration_scale = tk.Scale(
                duration_frame,
                from_=5,
                to=300,
                variable=self.duration_var,
                orient=tk.HORIZONTAL,
                command=self.update_duration_label
            )
        duration_scale.pack(fill=tk.X)

        # Action buttons with Material elevation
        buttons_frame = ttk.Frame(control_card)
        buttons_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Record button (primary action)
        self.record_button = ttk.Button(
            buttons_frame,
            text="Start Recording",
            command=self.toggle_recording,
            bootstyle="success" if MATERIAL_THEME else None,
            width=30
        )
        self.record_button.pack(pady=(0, 10))
        self.record_button.state(["disabled"])
        
        # Secondary action buttons
        secondary_buttons = ttk.Frame(buttons_frame)
        secondary_buttons.pack(fill=tk.X)
        
        self.transcribe_button = ttk.Button(
            secondary_buttons,
            text="Transcribe Only",
            command=self.transcribe_only,
            bootstyle="warning" if MATERIAL_THEME else None
        )
        self.transcribe_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.transcribe_button.state(["disabled"])
        
        self.process_button = ttk.Button(
            secondary_buttons,
            text="Full Analysis",
            command=self.process_audio,
            bootstyle="info" if MATERIAL_THEME else None
        )
        self.process_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 0))
        self.process_button.state(["disabled"])

        # Progress bar with Material styling
        self.progress = ttk.Progressbar(
            control_card,
            mode="indeterminate",
            bootstyle="success-striped" if MATERIAL_THEME else None
        )
        self.progress.pack(fill=tk.X, pady=(15, 0))

        # Results card
        results_card = ttk.Labelframe(
            main_container,
            text="Results",
            padding=15,
            bootstyle="secondary" if MATERIAL_THEME else None
        )
        results_card.pack(fill=tk.BOTH, expand=True)

        # Transcript section
        transcript_header = ttk.Frame(results_card)
        transcript_header.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(
            transcript_header,
            text="Transcript",
            font=("Segoe UI", 11, "bold")
        ).pack(side=tk.LEFT)

        transcript_frame = ttk.Frame(results_card)
        transcript_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        self.transcript_text = scrolledtext.ScrolledText(
            transcript_frame,
            height=10,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            borderwidth=2
        )
        self.transcript_text.pack(fill=tk.BOTH, expand=True)

        # Topics section
        topics_header = ttk.Frame(results_card)
        topics_header.pack(fill=tk.X, pady=(0, 5))
        
        ttk.Label(
            topics_header,
            text="Extracted Topics",
            font=("Segoe UI", 11, "bold")
        ).pack(side=tk.LEFT)

        topics_frame = ttk.Frame(results_card)
        topics_frame.pack(fill=tk.BOTH, expand=True)
        
        self.topics_text = scrolledtext.ScrolledText(
            topics_frame,
            height=8,
            wrap=tk.WORD,
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            borderwidth=2
        )
        self.topics_text.pack(fill=tk.BOTH, expand=True)

        # Footer with Material typography
        footer_frame = ttk.Frame(main_container)
        footer_frame.pack(fill=tk.X, pady=(15, 0))
        
        ttk.Label(
            footer_frame,
            text="First processing may take longer due to model initialization",
            font=("Segoe UI", 9),
            bootstyle="secondary" if MATERIAL_THEME else None
        ).pack()




    """*************************************************************"""
    """Functions for UI behavior and pipeline operations beginning here"""
    """*************************************************************"""
    
    def update_duration_label(self, value=None):
        """Update duration label when slider changes."""
        duration = self.duration_var.get()
        self.duration_value_label.config(text=f"{duration} seconds")

    def initialize_pipeline(self):
        """Initialize the pipeline in the background."""
        try:
            self.update_status("Loading Whisper models...", "warning")
            
            # Configure pipeline with Whisper
            config = PipelineConfig()
            config.transcriber.transcriber_type = "whisper"
            config.transcriber.model_size = "small.en"
            logger.info("Using Whisper: small.en")
            
            self.pipeline = STTTopicPipeline(config)

            self.update_status("Ready (Whisper)", "success")
            self.record_button.state(["!disabled"])
        except Exception as e:
            self.update_status(f"Error: {str(e)}", "danger")
            logger.exception("Pipeline initialization error")
            messagebox.showerror("Initialization Error", str(e))
    
    def update_status(self, text: str, status_type: str = "info"):
        """Update status label with color."""
        self.status_label.config(text=text)
        if MATERIAL_THEME:
            bootstyle_map = {
                "success": "success",
                "danger": "danger",
                "warning": "warning",
                "info": "info",
                "orange": "warning",
                "red": "danger",
                "green": "success"
            }
            bootstyle = bootstyle_map.get(status_type, "info")
            self.status_label.config(bootstyle=bootstyle)
    
    def enable_button(self, button):
        """Enable a ttk button."""
        button.state(["!disabled"])
    
    def disable_button(self, button):
        """Disable a ttk button."""
        button.state(["disabled"])
    
    def update_mode_ui(self):
        """Update UI based on selected mode."""
        mode = self.mode_var.get()
        if mode == "streaming":
            self.duration_var.set(60)  # Default for streaming
            self.disable_button(self.transcribe_button)
        else:
            if self.temp_audio_path:
                self.enable_button(self.transcribe_button)
            else:
                self.disable_button(self.transcribe_button)
    
    def reinitialize_transcriber(self):
        """Reinitialize the transcriber based on selected transcriber type."""
        try:
            transcriber_type = self.transcriber_var.get()
            
            # Update pipeline config
            config = PipelineConfig()
            config.transcriber.transcriber_type = transcriber_type
            
            if transcriber_type == "faster-whisper":
                config.transcriber.model_size = "small.en"
                logger.info("Reinitializing with Faster Whisper: small.en")
            else:  # whisper
                config.transcriber.model_size = "small.en"
                logger.info("Reinitializing with Whisper: small.en")
            
            # Create new pipeline with updated config
            self.pipeline = STTTopicPipeline(config)
            
        except Exception as e:
            logger.exception("Failed to reinitialize transcriber")
            raise RuntimeError(f"Failed to initialize transcriber: {e}")
    
    def toggle_recording(self):
        """Toggle between start and stop recording based on mode."""
        mode = self.mode_var.get()
        
        if mode == "streaming":
            if self.is_streaming:
                self.stop_streaming()
            else:
                self.start_streaming()
        else:
            if not self.is_recording:
                self.start_recording()
    
    def start_streaming(self):
        """Start real-time streaming transcription."""
        if self.is_streaming:
            return
        
        self.is_streaming = True
        self.streaming_text = ""
        
        # Clear previous results
        self.transcript_text.delete(1.0, tk.END)
        self.topics_text.delete(1.0, tk.END)
        self.topics_text.insert(1.0, "(Streaming mode - process after stopping)")
        
        self.record_button.config(text="Stop Streaming")
        if MATERIAL_THEME:
            self.record_button.config(bootstyle="danger")
        self.process_button.state(["disabled"])
        self.update_status("Streaming... Speak now!", "red")
        
        # Initialize streaming transcriber
        self.reinitialize_transcriber()
        self.streaming_transcriber = StreamingTranscriber(
            transcriber=self.pipeline.transcriber,
            sample_rate=16000,
            chunk_duration=2.0,
            callback=self.on_streaming_text,
        )
        self.streaming_transcriber.start_streaming()
    
    def stop_streaming(self):
        """Stop real-time streaming transcription."""
        if not self.is_streaming:
            return
        
        self.is_streaming = False
        
        if self.streaming_transcriber:
            self.streaming_transcriber.stop_streaming()
        
        self.record_button.config(text="Start Recording")
        if MATERIAL_THEME:
            self.record_button.config(bootstyle="success")
        if self.streaming_text:
            self.process_button.state(["!disabled"])
        else:
            self.process_button.state(["disabled"])
        self.update_status("Streaming stopped. Ready to analyze.", "green")
        
        # Save streaming text to temp file
        if self.streaming_text.strip():
            import tempfile
            from pathlib import Path
            from datetime import datetime
            
            temp_dir = Path(tempfile.gettempdir()) / "stt_topic_modeling"
            temp_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.temp_audio_path = str(temp_dir / f"streaming_{timestamp}.txt")
            
            with open(self.temp_audio_path, "w", encoding="utf-8") as f:
                f.write(self.streaming_text)
            
            messagebox.showinfo(
                "Streaming Complete",
                f"Captured {len(self.streaming_text)} characters\nClick 'Full Analysis' to extract topics",
            )
    
    def on_streaming_text(self, text: str):
        """Callback for streaming transcription text."""
        self.streaming_text += " " + text
        self.transcript_text.insert(tk.END, " " + text)
        self.transcript_text.see(tk.END)
        self.root.update()
    def start_recording(self):
        """Start recording audio."""
        if self.is_recording:
            return

        duration = self.duration_var.get()
        self.is_recording = True
        self.record_button.config(text="Recording...")
        self.record_button.state(["disabled"])
        if MATERIAL_THEME:
            self.record_button.config(bootstyle="danger")
        self.process_button.state(["disabled"])
        self.update_status(f"Recording for {duration} seconds...", "red")
        self.progress.start()

        # Record in background thread to avoid freezing UI
        import threading
        record_thread = threading.Thread(
            target=self.record_audio_async, 
            args=(duration,),
            daemon=True
        )
        record_thread.start()

    def record_audio_async(self, duration: float):
        """Record audio asynchronously in background thread."""
        try:
            self.recorded_audio = self.recorder.record_audio(duration)

            # Save to temporary file
            temp_dir = Path(tempfile.gettempdir()) / "stt_topic_modeling"
            temp_dir.mkdir(exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.temp_audio_path = str(temp_dir / f"recording_{timestamp}.wav")
            self.recorder.save_recording(self.recorded_audio, self.temp_audio_path)

            # Update UI from main thread
            self.root.after(0, self._recording_complete, duration)
        except Exception as e:
            # Update UI from main thread
            self.root.after(0, self._recording_failed, str(e))
    
    def _recording_complete(self, duration: float):
        """UI update after successful recording."""
        self.is_recording = False
        self.record_button.config(text="Start Recording")
        self.record_button.state(["!disabled"])
        if MATERIAL_THEME:
            self.record_button.config(bootstyle="success")
        self.transcribe_button.state(["!disabled"])
        self.process_button.state(["!disabled"])
        self.progress.stop()
        self.update_status("Recording complete. Ready to process.", "green")

        messagebox.showinfo(
            "Success",
            f"Recording saved!\nDuration: {duration}s\nReady to process.",
        )
    
    def _recording_failed(self, error_msg: str):
        """UI update after failed recording."""
        self.is_recording = False
        self.record_button.config(text="Start Recording")
        self.record_button.state(["!disabled"])
        if MATERIAL_THEME:
            self.record_button.config(bootstyle="success")
        self.transcribe_button.state(["!disabled"])
        self.progress.stop()
        self.update_status("Recording failed", "red")
        messagebox.showerror("Recording Error", error_msg)

    def transcribe_only(self):
        """Transcribe the recorded audio without topic extraction."""
        if not self.temp_audio_path:
            messagebox.showwarning("Warning", "Please record audio first!")
            return

        try:
            self.transcribe_button.state(["disabled"])
            self.process_button.state(["disabled"])
            self.record_button.state(["disabled"])
            self.update_status("Transcribing audio...", "orange")
            self.progress.start()

            # Clear previous results
            self.transcript_text.delete(1.0, tk.END)
            self.topics_text.delete(1.0, tk.END)
            self.topics_text.insert(1.0, "(Transcription only - no topic analysis)")

            # Reinitialize with selected transcriber
            self.reinitialize_transcriber()

            # Transcribe in background
            self.root.after(100, self.transcribe_only_async)
        except Exception as e:
            self.transcribe_button.state(["!disabled"])
            self.process_button.state(["!disabled"])
            self.record_button.state(["!disabled"])
            self.progress.stop()
            messagebox.showerror("Transcription Error", str(e))
    
    def transcribe_only_async(self):
        """Transcribe audio asynchronously."""
        try:
            # Just transcribe
            transcript = self.pipeline.transcribe_audio(self.temp_audio_path)

            # Display transcript
            self.transcript_text.insert(1.0, transcript)

            self.transcribe_button.state(["!disabled"])
            self.process_button.state(["!disabled"])
            self.record_button.state(["!disabled"])
            self.progress.stop()
            self.update_status("Transcription complete!", "green")

            messagebox.showinfo(
                "Success",
                f"Transcription complete!\n\nLength: {len(transcript)} characters",
            )
        except Exception as e:
            self.transcribe_button.state(["!disabled"])
            self.process_button.state(["!disabled"])
            self.record_button.state(["!disabled"])
            self.progress.stop()
            self.update_status("Transcription failed", "red")
            messagebox.showerror("Transcription Error", str(e))
            logger.exception("Transcription error")
    
    def process_audio(self):
        """Process the recorded audio and extract topics."""
        if not self.temp_audio_path:
            messagebox.showwarning("Warning", "Please record audio first!")
            return

        try:
            self.process_button.state(["disabled"])
            self.transcribe_button.state(["disabled"])
            self.record_button.state(["disabled"])
            self.update_status("Processing audio...", "orange")
            self.progress.start()

            # Clear previous results
            self.transcript_text.delete(1.0, tk.END)
            self.topics_text.delete(1.0, tk.END)

            # Reinitialize with selected transcriber
            self.reinitialize_transcriber()

            # Process in background
            self.root.after(100, self.process_audio_async)
        except Exception as e:
            self.process_button.state(["!disabled"])
            self.transcribe_button.state(["!disabled"])
            self.record_button.state(["!disabled"])
            self.progress.stop()
            messagebox.showerror("Processing Error", str(e))

    def process_audio_async(self):
        """Process audio asynchronously."""
        try:
            # Check if this is streaming text (not audio file)
            if self.temp_audio_path.endswith('.txt'):
                # Already have transcript from streaming - just process topics
                transcript = self.streaming_text
                
                # Preprocess and extract topics using pipeline methods
                chunks = self.pipeline.preprocess_text(transcript)
                results = self.pipeline.extract_topics(chunks)
                
                # Add transcript and chunks to results
                results["transcript"] = transcript
                results["chunks"] = chunks
            else:
                # Run full pipeline for audio files
                results = self.pipeline.run(
                    self.temp_audio_path, save_results=True
                )

            # Display transcript
            self.transcript_text.insert(1.0, results["transcript"])

            # Display topics
            topics_str = "Top Topics:\n\n"
            topic_info = results["topic_info"]

            # Get top topics (include ALL topics, even -1)
            if hasattr(topic_info, "iterrows"):
                topic_count = 0
                for idx, row in topic_info.head(10).iterrows():
                    topic_id = row.get("Topic", idx)
                    count = row.get("Count", 0)
                    words = row.get("Representation", [])
                    
                    if isinstance(words, list):
                        words_str = ", ".join(words[:5])
                    else:
                        words_str = str(words)

                    # Label topic -1 as "General/Uncategorized"
                    if topic_id == -1:
                        topics_str += f"General Topic ({count} chunks):\n"
                    else:
                        topics_str += f"Topic {topic_id} ({count} chunks):\n"
                    
                    topics_str += f"  Keywords: {words_str}\n\n"
                    topic_count += 1
                
                if topic_count == 0:
                    topics_str += "No distinct topics found. Recording may be too short.\n"
            else:
                # Fallback if topic_info is not a DataFrame
                topic_count = 0
                for topic_id, words in list(results["topics"].items())[:10]:
                    words_str = ", ".join([w[0] for w in words[:5]])
                    
                    if topic_id == -1:
                        topics_str += f"General Topic:\n"
                    else:
                        topics_str += f"Topic {topic_id}:\n"
                    
                    topics_str += f"  Keywords: {words_str}\n\n"
                    topic_count += 1
                
                if topic_count == 0:
                    topics_str += "No topics found. Try recording for at least 60 seconds.\n"

            self.topics_text.insert(1.0, topics_str)

            self.process_button.state(["!disabled"])
            self.transcribe_button.state(["!disabled"])
            self.record_button.state(["!disabled"])
            self.progress.stop()
            self.update_status("Processing complete!", "green")

            messagebox.showinfo(
                "Success",
                f"Processing complete!\n\nTranscript: {len(results['transcript'])} chars\nTopics: {len(results['topics'])}\n\nResults saved to 'output/' folder",
            )
        except Exception as e:
            self.process_button.state(["!disabled"])
            self.transcribe_button.state(["!disabled"])
            self.record_button.state(["!disabled"])
            self.progress.stop()
            messagebox.showerror("Processing Error", str(e))
            logger.exception("Processing error")


def main():
    """Main entry point for the GUI application."""
    # Create GUI
    if MATERIAL_THEME:
        root = ttk.Window(themename="cosmo")  # Material-inspired theme
    else:
        root = tk.Tk()
    
    app = STTTopicApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
