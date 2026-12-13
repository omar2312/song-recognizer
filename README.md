# Song Recognizer — Audio Fingerprinting (مشروع DSP رقم 2)

برنامج شبيه بـ Shazam: يتعرف على الأغنية من كليب 3 ثواني حتى مع وجود noise.

الـ **FFT** والـ **STFT** والـ **resampling** والـ **hash table** مكتوبين من الصفر.
`soundfile` / `ffmpeg` للقراءة وفك ضغط الملفات فقط، و`matplotlib` للرسم فقط.
`numpy.fft` مستخدم في ملف الاختبارات فقط كمرجع نتأكد بيه إن الـ FFT بتاعنا صح.

## 1) التشغيل

محتاج Python 3.9 أو أحدث.

```bash
pip install -r requirements.txt

# حط الـ 50 أغنية (mp3 / wav / flac / ogg) في فولدر songs
python main.py build songs

# اعمل كليب تجربة 3 ثواني فيه noise من أي أغنية
python main.py make-clip "songs/اسم الأغنية.mp3" --snr 5 -o clip.wav

# اتعرف عليه
python main.py identify clip.wav --plot result.png

# الواجهة الرسومية (الأسهل في المناقشة)
python gui.py

# التقييم الكامل: دقة + noise + سرعة (النتايج في فولدر results)
python evaluate.py
python evaluate.py --unknown other_songs     # أغاني مش في الـ database لاختبار الرفض

# الاختبارات
python -m unittest discover -s tests -v
```

التسجيل من المايك (اختياري، **لم يتم اختباره على جهاز حقيقي**):
`pip install sounddevice` ثم `python main.py record`

- اسم الملف هو اسم الأغنية اللي بيظهر في النتيجة.
- لو غيرت أي parameter خاص بالبصمة في `shazam/config.py` لازم تعمل `build` تاني.
- الأسماء العربي شغالة، لكن في عنوان الرسمة (matplotlib) الحروف ممكن تظهر مقطعة.

## 2) هيكل المشروع

| الملف | وظيفته |
|---|---|
| `shazam/audio.py` | قراءة الصوت، تحويله mono، و resampling بـ windowed-sinc |
| `shazam/dsp.py` | **FFT** (radix-2)، Hamming window، **STFT** |
| `shazam/fingerprint.py` | اختيار الـ peaks وعمل الـ hashes |
| `shazam/hashtable.py` | **Hash table** (open addressing + linear probing) |
| `shazam/database.py` | بناء الـ database وحفظها وتحميلها |
| `shazam/recognizer.py` | المطابقة، الـ confidence، وقياس الوقت |
| `shazam/noise.py` | إضافة noise ومحاكاة تسجيل الموبايل |
| `shazam/plots.py` | رسم الـ spectrogram والـ histogram |
| `shazam/config.py` | كل الـ parameters |
| `main.py` / `gui.py` / `evaluate.py` | سطر الأوامر / الواجهة / التقييم |

## 3) شرح الخوارزمية

```
audio → mono → 11025 Hz → STFT → peaks → hashes → hash table → offset voting → النتيجة
```

### (أ) Pre-processing
- بنحول الصوت لـ mono وبعدين 11025 Hz، فبنشتغل على الترددات لحد حوالي 5.5 kHz وبنقلل الحسابات.
- قبل تقليل الـ sampling rate لازم low-pass filter لمنع الـ **aliasing**.
  الفلتر هنا `h[d] = 2·fc·sinc(2·fc·d) × Hamming` ومتطبق بطريقة polyphase.

### (ب) FFT
خوارزمية Cooley-Tukey (radix-2, decimation in time):
1. إعادة ترتيب العينات بـ **bit reversal**.
2. `log2(N)` مرحلة من الـ butterflies:
   `X[k] = E[k] + W^k·O[k]` و `X[k+N/2] = E[k] − W^k·O[k]`

التعقيد `O(N log N)` بدل `O(N²)` للـ DFT المباشر. عند N=1024: حوالي 5120 عملية ضرب
مركبة بدل حوالي مليون.

### (ج) STFT

`X[m,k] = Σ x[n + mH] · w[n] · e^(−j2πkn/N)`

- `N = 1024` (93 ms)، و `H = 256` (23 ms، يعني overlap 75%).
- Hamming window: `w[n] = 0.54 − 0.46·cos(2πn/(N−1))` لتقليل الـ spectral leakage.
- دقة التردد `fs/N = 10.8 Hz`. الـ window الأطول تحسن دقة التردد وتقلل دقة الزمن.
- بناخد 513 bin فقط لأن الإشارة real والـ spectrum متماثل.

### (د) Constellation map
- الـ peak هو نقطة قيمتها أكبر من كل جيرانها (±10 bins و ±5 frames).
- بناخد أقوى 30 peak في كل ثانية للـ database، و45 للكليب.
- ليه الـ peaks؟ لأنها أقوى نقط في الإشارة فبتفضل ظاهرة مع الـ noise، ومكانها مش بيتأثر بعلو الصوت.

### (هـ) Combinatorial hashing
كل peak (anchor) بنربطه بحد أقصى 8 peaks بعده:

```
hash (26 bit) = f1 (10 bit) | f2 (10 bit) | Δt (6 bit)
القيمة المخزنة = (رقم الأغنية، زمن الـ anchor)
```

الـ peak لوحده متكرر جداً، لكن الزوج مميز أكتر بكتير، و`Δt` مش بيعتمد على مكان قص الكليب.

### (و) Hash table
- حجم الجدول `2^b`، والـ load factor أقل من أو يساوي 0.5.
- الـ hash function: Fibonacci hashing `(key × 0x9E3779B97F4A7C15) >> (64 − b)`.
- الـ collisions بتتحل بـ linear probing.
- كل slot فيه `(key, start, count)`، وكل السجلات اللي ليها نفس الـ key متخزنة ورا بعض.
- الـ lookup في المتوسط **O(1)** وبيحتاج حوالي 1.1 probe.
- قراءة السجلات الراجعة نفسها `O(count)`، وعددها بيزيد مع حجم الـ database (ده في مرحلة الـ voting).

### (ز) Matching — أهم فكرة
لكل hash متطابق بنحسب `offset = t_song − t_query`.
- لو الأغنية صح: عدد كبير من الـ hashes هيدي **نفس الـ offset**، فيظهر spike في الـ histogram.
- لو غلط: الـ offsets بتتوزع عشوائي.

الـ **score** = أعلى قيمة في الـ histogram (بعد دمج كل bin مع اللي جنبه).
والكليب بيتحلل مرتين (shift 0 و 128 عينة) لأنه غالباً مش بيبدأ على حدود frame.

![مثال](results/example_match.png)

### (ح) Confidence وقرار القبول
- القبول: `score ≥ 10` **و** `score ≥ 1.8 × score المركز التاني`.
- `confidence = (1 − s2/s1) × min(1, s1/20) × 100`
- ده **مؤشر تقديري وليس احتمال**: بيقيس الفرق بين الأول والتاني وكمية الأدلة.

## 4) النتايج

**بيانات الاختبار:** 50 مقطوعة حقيقية (138.5 دقيقة) من موسيقى لعبتين مفتوحتين المصدر على
GitHub: ‏[Wesnoth](https://github.com/wesnoth/wesnoth) و[SuperTux](https://github.com/SuperTux/supertux).
200 كليب عشوائي مدة كل واحد 3 ثواني (مع استبعاد الأجزاء شبه الصامتة).
الـ noise مضاف صناعياً بعد التحويل لـ 11025 Hz، فالـ SNR محسوب داخل النطاق المستخدم فعلاً.
حدود القبول اتظبطت على مجموعة أغاني منفصلة وكليبات مختلفة عن بتاعة الاختبار.

| الحالة | الأغنية الصح في المركز الأول | صح ومقبولة |
|---|---|---|
| Clean | 100% | 100% |
| White noise 20 dB | 100% | 100% |
| White noise 10 dB | 99% | 98.5% |
| White noise 5 dB | 99% | 97% |
| White noise 0 dB | 97.5% | 93.5% |
| White noise −5 dB | 93.5% | 80.5% |
| Pink noise 5 dB | 98% | 97.5% |
| Pink noise 0 dB | 96% | 88.5% |
| صوت واطي (×0.05) | 100% | 100% |
| محاكاة موبايل + صدى + noise 10 dB | 99.5% | 97.5% |
| MP3 32 kbps | 100% | 100% |
| أغنية تانية في الخلفية 5 dB | 99% | 96.5% |

في الـ 2400 محاولة دي البرنامج **ما أعلنش أي أغنية غلط**: كل خطأ كان "No reliable match".

![accuracy](results/accuracy.png)

**رفض الأغاني اللي مش في الـ database** (84 كليب من 21 أغنية):
قبول غلط 7 (8.3%) للكليبات النضيفة، و4 (4.8%) مع noise.
في الحالة النضيفة 4 من الـ 7 سببهم إن `cavetheme` (بره الـ database) نسخة تانية من
`cavetheme_alt` (جواها). الباقي 3 تطابقات مع أغاني مختلفة بالاسم.
لو عايز رفض أشد ارفع `MIN_SCORE`، لكن الدقة في الـ noise العالي هتقل.

**السرعة** (على جهاز بـ 2 CPU cores):

| المرحلة | المتوسط |
|---|---|
| بناء الـ database (50 أغنية، 1.9 مليون hash) | حوالي دقيقتين |
| Query processing (resample + STFT + peaks + hashes) | 45 ms |
| Hash lookups (حوالي 1760 lookup) | 0.9 ms |
| Offset voting | 14 ms |
| **إجمالي التعرف** | **60 ms** |
| متوسط الـ lookup الواحد | 0.50 µs (‏1.11 probe) |

**إثبات O(1):** من 10 أغاني لـ 50 أغنية (الـ hashes زادت حوالي 4 مرات) وقت الـ lookup فضل
بين 0.24 و 0.31 µs في حلقة قياس منفصلة. التفاصيل في `results/report.txt`.

## 5) حدود المشروع
- ما بيتعرفش على cover أو أداء live، لازم نفس التسجيل.
- تغيير السرعة أو الـ pitch بيغير الترددات والأزمنة فالـ hashes مش هتتطابق.
- الأجزاء المتكررة (الكورس) ممكن تدي موضع مختلف داخل نفس الأغنية.
- النتايج على موسيقى ألعاب و noise صناعي. الأرقام على أغانيك وتسجيل مايك حقيقي ممكن تختلف،
  فشغل `evaluate.py` على الـ database بتاعتك.

## 6) أسئلة متوقعة في المناقشة

**ليه Hamming مش rectangular window؟**
القص المفاجئ بيعمل side lobes عالية (حوالي −13 dB)، أما Hamming فحوالي −43 dB، فالـ leakage
أقل والـ peaks أوضح. المقابل إن الـ main lobe أعرض.

**ليه overlap؟**
أطراف الـ window قيمتها صغيرة، فمن غير overlap بنفقد معلومات عندها. وكمان بيقلل تأثير عدم
محاذاة الكليب مع الـ frames.

**ليه ما بنقارنش الإشارتين بـ cross-correlation؟**
لازم نقارن مع كل أغنية وكل موضع فيها، وده بطيء وبيكبر مع الـ database. الـ hashing بيوصل
للمرشحين مباشرة.

**إيه فايدة FAN_OUT؟**
كل ما يزيد، فرصة إن أزواج كافية تنجو من الـ noise تزيد، لكن حجم الـ database والوقت يزيدوا.

**ليه الـ load factor أقل من 0.5؟**
مع linear probing عدد الـ probes بيزيد بسرعة لما الجدول يقرب يتملي.
