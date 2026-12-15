# Demo video script

Narration of `demo.mp4`, recorded by `scripts/make_video.py`.

## BhashaScribe

- This is BhashaScribe, a speech recognition app for five Indian languages: Hindi, Bengali, Marathi, Gujarati and Tamil.
- It's Whisper small, fine-tuned on about eighteen hours of speech per language, and it runs on an ordinary laptop CPU.
- On the FLEURS test set it gets forty percent of words wrong, against ninety for the original model, and fifty-eight for Whisper large-v3.
- Let me show you how it works.

## Live transcription

- We'll start with live transcription, on the home page.
- On the right, you choose the spoken language or leave it on auto-detect, and decide whether you want an English translation.
- I'll keep this one to the transcript, and show translation with a file later on.
- I'll press Start, and play a recording of a Hindi speaker into the microphone.
- [A Hindi speaker, from the FLEURS test set]
- Words appear while the speaker is still talking. The grey ones are tentative, and once the speaker pauses, the sentence settles into its final form.
- Now caption mode, for a talk or a video call.
- [The second sentence, in caption mode]
- It fills the screen with large text. Escape closes it.
- The language was detected on its own, shown here as Hindi.
- When I stop, the session is saved to history, and the transcript tools appear.
- This switch shows the text in Roman script, for anyone who can't read Devanagari.
- And this one underlines the words the model was least sure about.
- Below the transcript, you can say whether it was right, and send a correction if it wasn't.

## File transcription

- Next, file mode.
- You can upload audio or video up to five minutes long, record in the browser, or use one of the sample clips.
- I'll ask for the transcript and the English translation together, and transcribe the Hindi sample.
- The server finds the pauses, transcribes each stretch of speech, and lines every word up with the audio.
- Here's the result: the Hindi transcript on the left, the English translation on the right, and the waveform above.
- Press play, and the sentence being spoken is highlighted.
- [The Hindi sample playing]
- Clicking a timestamp jumps straight to that sentence.
- If a word is wrong, click it and type the correction. Enter saves it, and Escape cancels.
- Then copy the text, or download it as plain text, subtitles or JSON.

## History

- Both sessions are now in History. They're kept only in your browser, never on the server.
- You can open one again, rename it or delete it, and every tool from before still works.

## Benchmarks

- The Benchmarks page shows how the model compares with the original Whisper.
- On FLEURS, the fine-tuned model is ahead in every language, and on average it makes less than half the errors of Whisper small.
- These tabs switch to the Kathbath test sets, including speech recorded over phone lines and in noisy rooms.
- The next chart adds background noise step by step. The model stays well ahead all the way down.
- It identifies the language correctly ninety-nine percent of the time. The base models often mistake Marathi for Hindi.
- Further down are the live-mode delays, and how many speakers one server can handle, all measured on a laptop CPU.

## Interface

- The whole interface is also available in Hindi.
- And there's a dark theme as well.

## On a phone

- It works on a phone too, with the same features in a layout made for a small screen.
- The menu holds the other pages.

## How it works

- So how does it work?
- The model is Whisper small, fine-tuned with LoRA on a free Kaggle GPU. Background noise, phone-line filtering and low-bitrate audio were mixed into the training data, so it copes with real recordings.
- It's converted to CTranslate2 with eight-bit weights, which makes it two hundred and thirty-eight megabytes, and quick enough on a CPU.
- A FastAPI backend transcribes uploaded files, and streams live audio over a WebSocket, using voice activity detection to tell when a sentence has ended.
- And the web app is built with Next.js, React and TypeScript.

## Run it yourself

- The code, the training notebook and every evaluation result are in the repository.
- To run it yourself, start the backend with make dev, and the web app with npm run dev.
- Thanks for watching.
