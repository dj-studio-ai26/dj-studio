import os, subprocess, tempfile, gc, qrcode, gradio as gr, librosa, numpy as np, soundfile as sf, torch
from pydub import AudioSegment

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def genera_qr(link_testo):
    qr = qrcode.QRCode(version=1, box_size=10, border=2)
    qr.add_data(link_testo)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#00f2fe", back_color="#0b0f19")
    return img.get_image()

def analizza_bpm_veloce(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=60, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
    return bpm if bpm > 0 else 120.0

def estrai_vocals_segmento(audio_array, sr, temp_dir, nome_temp):
    in_wav = os.path.join(temp_dir, f"{nome_temp}_in.wav")
    sf.write(in_wav, audio_array.T, sr)
    cmd = ["demucs", "--two-stems=vocals", "-n", "htdemucs", "-d", DEVICE, "-o", temp_dir, in_wav]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    voc_path = os.path.join(temp_dir, "htdemucs", f"{nome_temp}_in", "vocals.wav")
    inst_path = os.path.join(temp_dir, "htdemucs", f"{nome_temp}_in", "no_vocals.wav")
    y_voc, _ = librosa.load(voc_path, sr=sr, mono=False)
    y_inst, _ = librosa.load(inst_path, sr=sr, mono=False)
    return y_voc, y_inst

def crea_mega_dj_set(lista_file, secondi_transizione, ordine_casuale, progress=gr.Progress()):
    if not lista_file or len(lista_file) < 2:
        raise gr.Error("Carica almeno 2 canzoni!")
    files = [f.name if hasattr(f, 'name') else f for f in lista_file]
    if ordine_casuale:
        np.random.shuffle(files)
    sr_target = 44100
    campioni_fade = int(secondi_transizione * sr_target)
    totale = len(files)
    with tempfile.TemporaryDirectory() as temp_dir:
        output_wav = os.path.join(temp_dir, "set_completo.wav")
        progress(0, desc=f"Caricamento brano 1/{totale}...")
        y_curr, _ = librosa.load(files[0], sr=sr_target, mono=False)
        if y_curr.ndim == 1:
            y_curr = np.vstack([y_curr, y_curr])
        bpm_curr = analizza_bpm_veloce(files[0])
        with sf.SoundFile(output_wav, mode='w', samplerate=sr_target, channels=2, subtype='PCM_16') as out_file:
            for i in range(1, totale):
                progress(i / totale, desc=f"Mixaggio IA brano {i+1}/{totale} ({DEVICE.upper()})...")
                y_next, _ = librosa.load(files[i], sr=sr_target, mono=False)
                if y_next.ndim == 1:
                    y_next = np.vstack([y_next, y_next])
                bpm_next = analizza_bpm_veloce(files[i])
                rate = np.clip(bpm_curr / bpm_next, 0.85, 1.20)
                if abs(rate - 1.0) > 0.01:
                    y_next = np.array([librosa.effects.time_stretch(y_next[0], rate=rate), librosa.effects.time_stretch(y_next[1], rate=rate)])
                fade_len = min(campioni_fade, y_curr.shape[1] // 3, y_next.shape[1] // 3)
                out_file.write(y_curr[:, :-fade_len].T)
                coda_curr = y_curr[:, -fade_len:]
                testa_next = y_next[:, :fade_len]
                _, inst_curr = estrai_vocals_segmento(coda_curr, sr_target, temp_dir, f"coda_{i}")
                voc_next, inst_next = estrai_vocals_segmento(testa_next, sr_target, temp_dir, f"testa_{i}")
                fade_out = np.linspace(1.0, 0.0, fade_len)
                fade_in = np.linspace(0.0, 1.0, fade_len)
                transizione = (inst_curr * fade_out) + ((inst_next + voc_next) * fade_in)
                max_p = np.max(np.abs(transizione))
                if max_p > 0.98:
                    transizione = transizione / max_p * 0.95
                out_file.write(transizione.T)
                y_curr = y_next[:, fade_len:]
                bpm_curr = bpm_next
                gc.collect()
            out_file.write(y_curr.T)
        progress(0.95, desc="Esportazione MP3 alta qualitÃ ...")
        final_mp3 = os.path.join(tempfile.gettempdir(), "Mega_AI_DJ_Set.mp3")
        AudioSegment.from_wav(output_wav).export(final_mp3, format="mp3", bitrate="320k")
        msg = f"MIX COMPLETATO ({totale} brani)! Usa le forbici sull'onda per accorciare prima di scaricare."
        return final_mp3, msg

def aggiorna_condivisione(request: gr.Request):
    space_host = os.environ.get("SPACE_HOST")
    url_permanente = f"https://{space_host}" if space_host else str(request.headers.get("origin") or request.url)
    return url_permanente, genera_qr(url_permanente)

css_dj = """
body, .gradio-container { background: radial-gradient(circle at 50% 0%, #1a103c 0%, #090d16 55%, #05070c 100%) !important; color: #f8fafc !important; font-family: 'Segoe UI', Roboto, sans-serif !important; }
.header-club { text-align: center; padding: 25px 10px 15px 10px; background: linear-gradient(180deg, rgba(0, 242, 254, 0.08) 0%, rgba(0,0,0,0) 100%); border-bottom: 1px solid rgba(0, 242, 254, 0.2); border-radius: 24px; margin-bottom: 20px; }
#titolo-dj { background: linear-gradient(90deg, #00f2fe, #a855f7, #f43f5e); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.6em; font-weight: 900; letter-spacing: 3px; margin: 0; }
.subtitle-dj { color: #94a3b8; font-size: 1.05em; letter-spacing: 1.5px; text-transform: uppercase; margin-top: 8px; }
.equalizer-bar { display: flex; justify-content: center; align-items: flex-end; height: 24px; gap: 4px; margin-top: 12px; }
.eq-bar { width: 4px; background: linear-gradient(180deg, #00f2fe, #a855f7); border-radius: 2px; animation: pulseEq 1.2s infinite ease-in-out alternate; }
.eq-bar:nth-child(2) { animation-delay: 0.2s; height: 18px; }
.eq-bar:nth-child(3) { animation-delay: 0.4s; height: 24px; }
.eq-bar:nth-child(4) { animation-delay: 0.1s; height: 14px; }
.eq-bar:nth-child(5) { animation-delay: 0.3s; height: 22px; }
.eq-bar:nth-child(6) { animation-delay: 0.5s; height: 16px; }
.eq-bar:nth-child(7) { animation-delay: 0.25s; height: 20px; }
@keyframes pulseEq { 0% { transform: scaleY(0.3); opacity: 0.6; } 100% { transform: scaleY(1.0); opacity: 1; } }
.box-dj { background: rgba(17, 24, 39, 0.75) !important; backdrop-filter: blur(16px) !important; border: 1px solid rgba(0, 242, 254, 0.25) !important; border-radius: 20px !important; padding: 24px !important; margin-bottom: 18px !important; box-shadow: 0 10px 35px rgba(0, 0, 0, 0.6), inset 0 0 15px rgba(0, 242, 254, 0.05) !important; }
.section-title { color: #00f2fe !important; font-weight: 800; font-size: 1.05em; letter-spacing: 1.5px; margin-bottom: 12px; text-shadow: 0 0 10px rgba(0, 242, 254, 0.4); }
#btn-start { background: linear-gradient(90deg, #f43f5e 0%, #a855f7 50%, #00f2fe 100%) !important; border: none !important; color: #ffffff !important; font-weight: 900 !important; font-size: 1.25em !important; letter-spacing: 2.5px !important; border-radius: 16px !important; padding: 18px !important; box-shadow: 0 0 25px rgba(168, 85, 247, 0.5) !important; margin-bottom: 18px !important; }
.badge-status { display: inline-block; padding: 4px 12px; border-radius: 20px; background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; color: #34d399; font-size: 0.85em; font-weight: 700; margin-top: 10px; }
"""

with gr.Blocks(title="AI DJ Studio Pro") as app:
    gr.HTML('<div class="header-club"><h1 id="titolo-dj">AI DJ STUDIO PRO</h1><p class="subtitle-dj">Automatic Beatmatching & Neural Stem Mixing</p><div class="badge-status">SYSTEM ONLINE â€¢ 24/7 CLOUD DJ ENGINE</div><div class="equalizer-bar"><div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div><div class="eq-bar"></div></div></div>')
    with gr.Column(elem_classes="box-dj"):
        gr.HTML("<div class='section-title'>01 // DECK DI CARICAMENTO PLAYLIST</div>")
        file_multipli = gr.File(file_count="multiple", file_types=["audio"], label="Trascina qui le tue canzoni MP3/WAV (anche 100+ brani)")
        with gr.Row():
            durata_fade = gr.Slider(6, 20, value=12, step=1, label="Durata Crossfade DJ (secondi)")
            shuffle_check = gr.Checkbox(value=True, label="ModalitÃ  Shuffle (Ordine Casuale)")
    btn_genera = gr.Button("AVVIA AUTO-REMIX IA", elem_id="btn-start")
    with gr.Column(elem_classes="box-dj"):
        gr.HTML("<div class='section-title'>02 // MASTER OUTPUT & WAVEFORM TRIMMER</div>")
        log_box = gr.Textbox(label="Stato Console", interactive=False, value=f"PRONTO - Motore IA attivo su {DEVICE.upper()}")
        player_finale = gr.Audio(label="Ascolta, usa le forbici sull'onda per accorciare e scarica", type="filepath")
    with gr.Accordion("03 // CONDIVISIONE CLOUD (LINK FISSO & QR CODE)", open=True):
        with gr.Row(elem_classes="box-dj"):
            with gr.Column(scale=2):
                gr.Markdown("### Connetti altri dispositivi\nCopia questo link e invialo su WhatsApp o aprilo su un altro PC/telefono senza installare nulla.")
                link_box = gr.Textbox(label="Link Diretto Permanente", interactive=False)
            with gr.Column(scale=1):
                qr_img = gr.Image(label="Scansiona col Telefono", interactive=False, height=190, width=190)
    btn_genera.click(fn=crea_mega_dj_set, inputs=[file_multipli, durata_fade, shuffle_check], outputs=[player_finale, log_box])
    app.load(fn=aggiorna_condivisione, inputs=None, outputs=[link_box, qr_img])

app.launch(css=css_dj, pwa=True, server_name="0.0.0.0", server_port=7860, auth=("dj", "1234"), auth_message="AI DJ STUDIO PRO - Inserisci utente (dj) e password (1234)")
