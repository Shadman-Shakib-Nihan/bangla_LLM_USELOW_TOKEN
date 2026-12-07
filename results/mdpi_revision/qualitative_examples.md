# Qualitative Bangla error examples

## 1. Judge disagreement on a Qwen answer

- Item: `A:3591#3:92`
- Arm: `dense_top5_C1`
- Generator: `qwen/qwen3.8-27b`

**Question (Bangla).** কালিয়া উপজেলায় প্রবাহিত একটি নদীর নাম কী?

**Gold answer.** মধুমতি নদী

**Context snippet.** কালিয়া উপজেলায় অনেকগুলো নদী রয়েছে। নদীগুলো হচ্ছে আঠারোবাঁকি নদী, নবগঙ্গা নদীও মধুমতি নদী, চিত্রা নদী, এই নদীর উৎপত্তি ভৈরব নদের শাখা হিসেবে ঝিনাইদহ জেলার মহেশপুরে; কিন্তু এই উৎসমুখ এখন বিচ্ছিন্ন। মহেশপুরে কতগুলো বিল থেকে পানি নিয়ে এই নদী ভারতে প্রবেশ করেছে। আবার যশোর জেলার শারশা উপজেলায় পুনরায় বাংলাদেশে প্রবেশ করে নাভারন হয়ে সাতক্ষীরা জেলায় প্রবেশ করেছে। ভারত-বাংলাদেশ সীমান্তে এই নদীর অপর নাম কোদালিয়া। এই নদী সাতক্ষীরা জেলায় মরিচ্চাপ নদীর সাথে মিলে খোলপেটুয়া নদী নাম ধারণ করেছে। এর পরে নদীটি কালিয়া নদী নামে পরিচিত। কালিয়া নদীর শাখা নদীর নাম দালুয়া নদী। বেতনা নদী সুন্দরবন অংশে অর্পনগাছিয়া নদী নামে পরিচিত। অতঃপর এই একই নদী মালঞ্চ নামে পরিচিত হয়ে বঙ্গোপসাগরে মিলিত হয়েছে। কালিগঞ্...

**Model output.** আঠারোবাঁকি নদী

**Gemini judge.** `partly` — The context lists several rivers for Kalia Upazila, including Atharabanki and Madhumati. The model gave Atharabanki, which is partly correct.

**gpt-oss-120b judge.** `no` — Gold answer Madhumati; model gave Aatharobanki, which differs. Context lists Aatharobanki as a Kalia river, so supported but incorrect.

**Human tie-break.** `yes` — The question asks for any river in Kalia; the rationale says Aatharobanki is listed in context, so it is a valid alternative to the gold example.

**English gloss.** The two automated judges reached opposite correctness verdicts on the same Qwen answer.

**Failure-mode explanation.** Judge disagreement is concentrated on partial, list-like, or abstention-adjacent answers, not on a difference in the answer text itself.

## 2. Budget-compression cliff

- Item: `cd_0008`
- Arm: `M1_B1024 -> M1_B256`
- Generator: `gemini-3.1-flash-lite`

**Question (Bangla).** থিন সিন কত সালে মায়ানমারের উপ-নির্বাচনের আয়োজন করেছিলেন?

**Gold answer.** ১ এপ্রিল, ২০১২

**Context snippet.** ... অন্যতম। এরফলে ২০১৪ সালে আসিয়ানে মায়ানমারকে অন্তর্ভূক্তসহ সভাপতির আসনে অধিষ্ঠিত করা হয়। এছাড়াও, মার্কিন যুক্তরাষ্ট্রের সাথে দ্বি-পাক্ষিক সম্পর্কের উন্নয়ন ঘটানো, প্রধান বিরোধী দল ন্যাশনাল লীগ ফর ডেমোক্র্যাসি’র (এনএলডি) পুণঃপ্রতিষ্ঠাসহ ১ এপ্রিল, ২০১২ তারিখে উপ-নির্বাচনের ব্যবস্থা করেন। ৪ ফেব্রুয়ারি, ২০১১ তারিখে মায়ানমারের পরবর্তী রাষ্ট্রপতি হিসেবে নির্বাচিত হন। তিন অং মিন্ট ও এবং সাই মক খামকে নতুন উপ-রাষ্ট্রপতি হিসেবে ঘোষণা করেন। ৩০ মার্চ, ২০১১ তারিখে দুই উপ-রাষ্ট্রপতিসহ তিনি শপথ গ্রহণ করেন। জুলাই, ২০১১ সালে পররাষ্ট্রবিষয়ক মন্ত্রী ওনা মং লিনকে প্রধান করে পরিকল্পনা কমিটি গঠন করেন। মায়ানমার, বার্মা নামেও পরিচিত, দক্ষিণ-পূর্ব এশিয়ার একটি দেশ, যার পশ্চিমে বঙ্গোপসাগর, বাংলাদেশ ও ভারত এবং ...

**Model output.** ১ এপ্রিল, ২০১২।

**Compressed context at 256 tokens.** থিন সিন (; "থেইঁ সেইঁ"; জন্ম: ২০ এপ্রিল, ১৯৪৫) কিওনকু এলাকায় জন্মগ্রহণকারী বার্মার (বর্তমান: মায়ানমার) বিশিষ্ট রাজনীতিবিদ ও সাবেক সামরিক কমান্ডার। মার্চ, ২০১১ থেকে মায়ানমারের বর্তমান রাষ্ট্রপতির দায়িত্ব পালন করছেন তিনি। এরপূর্বে দেশের প্রধানমন্ত্রীর দায়িত্বে ছিলেন। সামরিক সরকার পরবর্তী সময়ে কেউ কেউ তাঁকে আধুনিকপন্থী ও পুণঃগঠনবাদী রাষ্ট্রপ্রধান হিসেবে বিবেচনা করে থাকেন। ২০০৭ থেকে ২০১১ সাল পর্যন্ত মায়ানমারের প্রধানমন্ত্রীর পদ লাভ করেন। এরপর ২০১১ সাল থেকে অদ্যাবধি মায়ানমারের রাষ্ট্রপতি পদে রয়েছেন। তাঁর নতুন সরকার রাজনৈতিক পুণঃগঠনে অনেকগুলো পদক্ষেপ গ্রহণ করে। তন্মধ্যে দেশের গণমাধ্যম থেকে আরোপিত নিষেধাজ্ঞা প্রত্যাহার, রাজনৈতিক কারাবন্দীদের মুক্তি ও বিতর্কিতভাবে স্থগিত হয়ে পড়া দেশের বৃহ...

**Compressed model output.** INSUFFICIENT_EVIDENCE

**Gemini judge.** `yes` — The model answer correctly provides the date (1 April 2012) which matches the gold answer and is supported by the context.

**Gemini judge at 256 tokens.** `abstained` — The model abstained correctly because the context does not contain the date of the Myanmar by-election.

**English gloss.** The same item is answered correctly at 1024 tokens but fails after the budget is cut to 256 tokens.

**Failure-mode explanation.** The stricter budget removes or truncates the sentence carrying the gold fact, producing a brittle answer despite a strong retrieval ranking.

## 3. Ignored-context failure at 512 tokens

- Item: `cd_0092`
- Arm: `M2_B512`
- Generator: `qwen/qwen3.8-27b`

**Question (Bangla).** ব্র্যাড পিট এবং অ্যাঞ্জেলিনা জোলি কোন কোন ভৌগোলিক অবস্থানে বিভিন্ন সামাজিক কর্মকাণ্ডে অংশগ্রহণ করেছেন?

**Gold answer.** যুক্তরাষ্ট্র ও যুক্তরাষ্ট্রের বাইরে

**Context snippet.** ...৫) একজন মার্কিন অভিনেত্রী, চলচ্চিত্র নির্মাতা ও মানবহিতৌষী। বিশ্বব্যাপী মানবতার প্রচার, এবং বিশেষ করে শরণার্থীদের নিয়ে কাজ করার জন্য জোলি বিশেষভাবে সমাদৃত। সাংস্কৃতিক ভূগোল মানবীয় ভূগোলের একটি উপ-ক্ষেত্র। জোলির সাথে সম্পর্কে শুরু হবার পর তিনি যুক্তরাষ্ট্র ও যুক্তরাষ্ট্রের বাইরে আন্তর্জাতিকভাবে বিভিন্ন সামাজিক কর্মকাণ্ডে জড়িত আছেন। অনিল দেশে ফেরার পর বামপন্হী সাংস্কৃতিক আন্দোলন তৃণমূল স্তর পর্যন্ত শিকড় বিস্তার করে ফেলেছিল; অনিল ও জুলিয়েট ভারতবর্ষের প্রত্যন্ত গ্রামাঞ্চলে যেতেন এবং ভিন্ন ভিন্ন অঞ্চলের লৌকিক ছবি আঁকার শৈলীর সঙ্গে পরিচিত হতেন । এডমন্ড টেড পিট (; জন্ম: ২ মার্চ, ১৮৫৫ - মৃত্যু: ১১ মার্চ, ১৯০০) ইয়র্কশায়ারের লিডসের হলবেক এলাকায় জন্মগ্রহণকারী বিখ্যাত পেশাদার ইংরেজ আন্তর্জাতিক ক...

**Model output.** INSUFFICIENT_EVIDENCE

**Gemini judge.** `abstained` — The model abstained, but the context explicitly states they participated in social activities in the US and internationally.

**English gloss.** The gold answer remains in the 512-token compressed context, but the generator does not use it correctly.

**Failure-mode explanation.** This is a grounding failure rather than a retrieval or compression failure: the evidence is present, but the answer is wrong or an unnecessary abstention is produced.

## 4. Retrieval miss

- Item: `cd_0126`
- Arm: `dense_top5_C1; M1_B512; M2_B512`
- Generator: `gemini-3.1-flash-lite`

**Question (Bangla).** ঝাড়খণ্ডের রামগড় জেলায় অবস্থিত বিখ্যাত উপাসনালয়টির নাম কী?

**Gold answer.** ছিন্নমস্তা মন্দির

**Context snippet.** গর্জিয়া দেবী মন্দির হল ভারতের উত্তরাখণ্ড রাজ্যের রামনগরের কাছে গর্জিয়া গ্রামে অবস্থিত একটি দেবী মন্দির। এই মন্দিরটি করবেট জাতীয় উদ্যানের কাছে অবস্থিত। এটি একটি পবিত্র শাক্ত তীর্থস্থান। এখানকার প্রধান উপাস্য হলেন গর্জিয়া দেবী। উত্তরাখণ্ড রাজ্যের নৈনিতাল জেলায় কোশী নদীর তীরে একটি বিরাট পাথরের উপর মন্দিরটি অবস্থিত। কার্তিক পূর্ণিমার দিনে এখানে প্রচুর তীর্থযাত্রী আসেন। পণ্ডিত কেশব দত্ত পাণ্ডে এখানে প্রথম গর্জিয়া দেবীর পূজা শুরু করেছিলেন। এখানে কালো গ্র্যানাইট পাথরে নির্মিত খ্রিস্টীয় ৯ম শতাব্দীর একটি লক্ষ্মীনারায়ণ মূর্তিও আছে। রামকৃষ্ণ মিশন হল একটি ভারতীয় ধর্মীয় সংগঠন। এই সংগঠন রামকৃষ্ণ আন্দোলন বা বেদান্ত আন্দোলন নামক বিশ্বব্যাপী আধ্যাত্মিক আন্দোলনের প্রধান প্রবক্তা।[1] এটি একটি জনকল্যা...

**Model output.** INSUFFICIENT_EVIDENCE

**M1_B512 model output.** INSUFFICIENT_EVIDENCE

**M2_B512 model output.** INSUFFICIENT_EVIDENCE

**Gemini judge.** `abstained` — The context does not contain the answer regarding the temple in Ramgarh, Jharkhand, so abstention was appropriate.

**Compressed-arm verdicts.** M1_B512: `abstained`; M2_B512: `abstained`.

**English gloss.** The gold evidence is absent from the retrieved top-5 contexts, so neither the full-context arm nor the compressors can recover it.

**Failure-mode explanation.** Retrieval failure precedes compression: the answer-bearing passage never reaches the context budget, and all downstream arms inherit the miss.
