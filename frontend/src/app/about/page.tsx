import type { Metadata } from "next";
import { getLocale, getTranslations } from "next-intl/server";
import Link from "next/link";
import type { ReactNode } from "react";

import { PageHero } from "@/components/layout/page-hero";
import { SITE } from "@/lib/site";

export async function generateMetadata(): Promise<Metadata> {
  const t = await getTranslations("about");
  return { title: t("title"), description: t("subtitle") };
}

interface Copy {
  sections: { title: string; body: ReactNode }[];
}

const external = "underline underline-offset-4 hover:text-foreground";

const EN: Copy = {
  sections: [
    {
      title: "What it does",
      body: (
        <>
          <p>
            Speak or upload audio in Hindi, Bengali, Marathi, Gujarati or Tamil and get a transcript
            in the original script, with optional English translation. The language is detected
            automatically. Live mode shows text while you speak; file mode handles recordings and
            video up to a few minutes and lets you play the audio alongside the transcript.
          </p>
          <p>
            Transcripts can be corrected in place, read in Roman script, downloaded as text,
            subtitles (SRT) or JSON, and kept in this browser&apos;s history.
          </p>
        </>
      ),
    },
    {
      title: "How it works",
      body: (
        <>
          <p>
            The model is Whisper small (244M parameters) fine-tuned with LoRA on about 18 hours per
            language of read and spontaneous speech from FLEURS and Kathbath, with background noise,
            phone-line and low-bitrate codec effects mixed in during training. It is converted to
            CTranslate2 with 8-bit weights so it runs on a two-core CPU.
          </p>
          <p>
            Live mode streams 16 kHz audio from the browser over a WebSocket. A voice activity
            detector finds pauses; partial text is re-decoded about once a second and words are
            shown once two decodes agree on them, so the text in progress changes little. When you
            pause, the sentence is decoded once more on its own and finalised.
          </p>
        </>
      ),
    },
    {
      title: "How well it works",
      body: (
        <>
          <p>
            On the FLEURS test set the average word error rate is 40%, against 90% for Whisper small
            and 58% for Whisper large-v3, a model ten times larger. Live mode is about six points
            less accurate than file mode. See{" "}
            <Link href="/benchmarks" className={external}>
              Benchmarks
            </Link>{" "}
            for every number and how it was measured.
          </p>
        </>
      ),
    },
    {
      title: "Limitations",
      body: (
        <ul className="list-disc space-y-1.5 pl-5">
          <li>
            Language detection is right about 99% of the time on test clips, but very short or
            code-mixed speech can be detected as the wrong language. Choosing the language avoids
            this.
          </li>
          <li>
            Accuracy drops on heavy accents, overlapping speakers, music and loud noise. Bengali
            loses more accuracy in live mode than the other languages.
          </li>
          <li>
            The demo server is a free CPU instance. It sleeps when idle and takes up to a minute to
            wake, and it serves only one or two live sessions at a time.
          </li>
          <li>Translation is direct speech-to-English and is weaker than the transcription.</li>
        </ul>
      ),
    },
    {
      title: "Privacy",
      body: (
        <p>
          Audio is processed in memory and discarded; it is never written to disk or logged. History
          lives in your browser&apos;s storage and can be deleted at any time. Feedback, if you send
          it, contains only the text and the language, never audio.
        </p>
      ),
    },
    {
      title: "Credits",
      body: (
        <ul className="list-disc space-y-1.5 pl-5">
          <li>
            <a href="https://github.com/openai/whisper" className={external}>
              Whisper
            </a>{" "}
            (MIT) and{" "}
            <a href="https://github.com/SYSTRAN/faster-whisper" className={external}>
              faster-whisper
            </a>{" "}
            (MIT).
          </li>
          <li>
            <a href="https://huggingface.co/datasets/google/fleurs" className={external}>
              FLEURS
            </a>{" "}
            (CC BY 4.0), the source of the sample clips, and{" "}
            <a href="https://github.com/AI4Bharat/vistaar" className={external}>
              Kathbath
            </a>{" "}
            by AI4Bharat (CC BY 4.0).
          </li>
          <li>
            <a href="https://github.com/snakers4/silero-vad" className={external}>
              Silero VAD
            </a>{" "}
            (MIT) and{" "}
            <a href="https://github.com/anoopkunchukuttan/indic_nlp_library" className={external}>
              Indic NLP Library
            </a>{" "}
            (MIT).
          </li>
        </ul>
      ),
    },
  ],
};

const HI: Copy = {
  sections: [
    {
      title: "यह क्या करता है",
      body: (
        <>
          <p>
            हिन्दी, बांग्ला, मराठी, गुजराती या तमिल में बोलें या ऑडियो अपलोड करें, और मूल लिपि में लिखित पाठ पाएँ,
            साथ में चाहें तो अंग्रेज़ी अनुवाद भी। भाषा अपने आप पहचानी जाती है। लाइव मोड बोलते समय ही पाठ दिखाता
            है; फ़ाइल मोड कुछ मिनट तक की रिकॉर्डिंग और वीडियो लेता है और ऑडियो को पाठ के साथ चलाने देता है।
          </p>
          <p>
            पाठ को वहीं सुधारा जा सकता है, रोमन लिपि में पढ़ा जा सकता है, TXT, SRT उपशीर्षक या JSON के रूप में
            डाउनलोड किया जा सकता है, और इस ब्राउज़र के इतिहास में रखा जा सकता है।
          </p>
        </>
      ),
    },
    {
      title: "यह कैसे काम करता है",
      body: (
        <>
          <p>
            मॉडल Whisper small (24.4 करोड़ पैरामीटर) है, जिसे LoRA से FLEURS और Kathbath के हर भाषा के लगभग
            18 घंटे के भाषण पर फ़ाइन-ट्यून किया गया है। प्रशिक्षण में पृष्ठभूमि शोर, फ़ोन-लाइन और कम-बिटरेट कोडेक के
            असर मिलाए गए थे। इसे 8-बिट CTranslate2 में बदला गया है ताकि यह दो कोर वाले CPU पर चल सके।
          </p>
          <p>
            लाइव मोड ब्राउज़र से 16 kHz ऑडियो WebSocket पर भेजता है। एक वॉइस-एक्टिविटी डिटेक्टर ठहराव
            पहचानता है; अधूरा पाठ लगभग हर सेकंड दोबारा डिकोड होता है और शब्द तभी दिखाए जाते हैं जब दो डिकोड
            उन पर सहमत हों। आपके रुकने पर वाक्य एक बार फिर डिकोड होकर पक्का हो जाता है।
          </p>
        </>
      ),
    },
    {
      title: "यह कितना सटीक है",
      body: (
        <p>
          FLEURS टेस्ट सेट पर औसत शब्द त्रुटि दर 40% है, जबकि Whisper small की 90% और दस गुना बड़े Whisper
          large-v3 की 58% है। लाइव मोड फ़ाइल मोड से लगभग छह अंक कम सटीक है। सभी आँकड़े और उन्हें मापने का तरीका{" "}
          <Link href="/benchmarks" className={external}>
            बेंचमार्क
          </Link>{" "}
          में देखें।
        </p>
      ),
    },
    {
      title: "सीमाएँ",
      body: (
        <ul className="list-disc space-y-1.5 pl-5">
          <li>
            टेस्ट क्लिप पर भाषा की पहचान लगभग 99% सही होती है, लेकिन बहुत छोटे या मिली-जुली भाषा वाले वाक्य
            गलत भाषा में पहचाने जा सकते हैं। भाषा चुन लेने से यह नहीं होता।
          </li>
          <li>
            भारी लहजे, एक साथ बोलते कई लोग, संगीत और तेज़ शोर में सटीकता घटती है। लाइव मोड में बांग्ला की सटीकता
            बाकी भाषाओं से ज़्यादा घटती है।
          </li>
          <li>
            डेमो सर्वर एक मुफ़्त CPU इंस्टेंस है। खाली रहने पर यह सो जाता है, जागने में एक मिनट तक लगता है, और एक
            समय में एक-दो लाइव सत्र ही चलाता है।
          </li>
          <li>अनुवाद सीधे भाषण से अंग्रेज़ी में होता है और लिप्यंतरण से कमज़ोर है।</li>
        </ul>
      ),
    },
    {
      title: "गोपनीयता",
      body: (
        <p>
          ऑडियो केवल मेमोरी में प्रोसेस होकर हटा दिया जाता है; वह कभी डिस्क पर नहीं लिखा जाता और लॉग नहीं
          होता। इतिहास आपके ब्राउज़र में रहता है और कभी भी हटाया जा सकता है। प्रतिक्रिया भेजने पर उसमें केवल पाठ
          और भाषा होती है, ऑडियो कभी नहीं।
        </p>
      ),
    },
    {
      title: "आभार",
      body: (
        <ul className="list-disc space-y-1.5 pl-5">
          <li>
            <a href="https://github.com/openai/whisper" className={external}>
              Whisper
            </a>{" "}
            (MIT) और{" "}
            <a href="https://github.com/SYSTRAN/faster-whisper" className={external}>
              faster-whisper
            </a>{" "}
            (MIT)।
          </li>
          <li>
            <a href="https://huggingface.co/datasets/google/fleurs" className={external}>
              FLEURS
            </a>{" "}
            (CC BY 4.0), जिससे नमूना क्लिप लिए गए हैं, और AI4Bharat का{" "}
            <a href="https://github.com/AI4Bharat/vistaar" className={external}>
              Kathbath
            </a>{" "}
            (CC BY 4.0)।
          </li>
          <li>
            <a href="https://github.com/snakers4/silero-vad" className={external}>
              Silero VAD
            </a>{" "}
            (MIT) और{" "}
            <a href="https://github.com/anoopkunchukuttan/indic_nlp_library" className={external}>
              Indic NLP Library
            </a>{" "}
            (MIT)।
          </li>
        </ul>
      ),
    },
  ],
};

export default async function AboutPage() {
  const t = await getTranslations("about");
  const locale = await getLocale();
  const copy = locale === "hi" ? HI : EN;
  return (
    <>
      <PageHero title={t("title")} subtitle={t("subtitle")} width="max-w-3xl" />
      <div className="mx-auto max-w-3xl px-4 py-6 sm:px-6 md:py-10">
        <div className="mt-4 space-y-10">
          {copy.sections.map((section) => (
            <section key={section.title} className="grid gap-3 md:grid-cols-[10rem_1fr] md:gap-8">
              <h2 className="text-xl font-semibold text-[var(--hero-title)]">{section.title}</h2>
              <div className="space-y-3 leading-relaxed text-foreground/85">{section.body}</div>
            </section>
          ))}
        </div>
        <div className="mt-12 flex flex-wrap gap-x-6 gap-y-2 border-t pt-6 text-sm">
          <a href={SITE.repo} className={external}>
            {t("source")}
          </a>
          <a href={SITE.model} className={external}>
            {t("modelCard")}
          </a>
        </div>
      </div>
    </>
  );
}
