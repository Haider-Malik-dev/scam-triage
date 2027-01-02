# scam-triage

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Someone forwards you a text: "Your account will be blocked today, update your PAN card here." What
is it, how is it trying to work on them, and how many other people got the same one? This tool sorts
suspicious texts into eight types, names the pressure tactics, says what to do next, and groups
thousands of reports into campaigns.

```
$ scamtriage check "Dear customer, your HBL account will be blocked today. Update your CNIC here: http://..."
Resembles: banking (90%)
Because of: account, today, customer your, dear
Tactic: authority, poses as someone you obey, such as a bank or the government
Tactic: time/urgency, sets a deadline so you act before you think
Next: Check the account in the bank's own app, or call the number printed on your card. Do not tap
the link, call the number or reply. If you already gave a password, card number or code, call your
bank now.
```

It does not decide whether a message is genuine. The reason is [below](#what-it-will-not-do).

## Results

22,033 English texts that people reported as scams, cross-validated in five parts. Macro F1 counts
every type the same, however rare it is.

| Accuracy / macro F1 | Every report | One per wording | Unseen campaigns |
| --- | --- | --- | --- |
| Always the most common type | 47.6% / 0.08 | 39.8% / 0.07 | 39.8% / 0.07 |
| Keyword rules | 66.9% / 0.53 | 61.7% / 0.51 | 61.7% / 0.51 |
| Model | 87.9% / 0.85 | 82.7% / 0.81 | 81.1% / 0.79 |

- **The usual test flatters the model.** Split the reports at random and 46% of the test texts have
  the same wording as one in training. Accuracy is then 87.9%. Keep every campaign on one side of the
  split and it is 81.1%, which is what to expect for a text nobody has reported yet. Part of the
  drop is a harder mix: copies are mostly bank scams, one of the easiest types.
- **It varies by campaign.** The five parts range from 78.4% to 84.8%. An earlier version, which read
  about 90 of the texts slightly differently, scored 80.7% with the campaigns dealt into other parts,
  so read these figures as give or take a point.
- **It knows when it is guessing.** On unseen campaigns it is confident about 75% of texts and right on
  90% of those. On the rest it is right 54% of the time, so it says "Not sure". Confident means what
  it means in `check`: a chance of at least 60%, at least three words that it knows, and not more
  new words than known ones.
- **Common tactics are found, rare ones are not.** F1 is 0.90 for posing as an authority, 0.89 for a
  deadline and 0.81 for a tempting offer, but 0.41 for distraction and close to zero for the two
  rarest. Overall it is 0.81, against 0.71 for always naming the two most common.

### By type, on unseen campaigns

| Type | Texts | Precision | Recall |
| --- | --- | --- | --- |
| delivery | 1,138 | 0.93 | 0.91 |
| hey mum/dad | 51 | 0.96 | 0.86 |
| banking | 5,561 | 0.93 | 0.91 |
| telecom | 1,287 | 0.80 | 0.81 |
| government | 1,216 | 0.79 | 0.78 |
| others | 3,402 | 0.69 | 0.66 |
| wrong number | 211 | 0.63 | 0.76 |
| spam | 1,093 | 0.59 | 0.71 |

## Campaigns

Senders change a name, an amount or a link and send the text again. Grouping reports by wording
turns 22,033 reports into 9,678 campaigns. 7,162 of those are a single report, and the largest 100
cover a third of everything.

| Reports | Wordings | The story |
| --- | --- | --- |
| 2,995 | 809 | Your bank account is blocked, update your PAN card |
| 388 | 157 | Your reward points expire today, redeem them here |
| 233 | 134 | Your electricity will be cut off tonight, call this number |
| 225 | 76 | Your Paytm account is suspended, call this number |
| 205 | 88 | Your SBI account will be blocked, update your PAN card |

The first and last row tell the same story in different words, which shows the limit of comparing
wording.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

scamtriage download                  # 9.5 MB, checksum verified
scamtriage evaluate                  # the tables above, 15 fits, several minutes
scamtriage train
scamtriage check "Your parcel is on hold, pay the fee at ..."
scamtriage check - < message.txt     # keeps the message out of the shell history
scamtriage campaigns reports.csv --column text --out campaigns.csv
scamtriage sort reports.csv --column text --out sorted.csv
pytest                               # invented messages, no download
```

`sort` does what `check` does for every row of a file, for example the inbox where people forward
suspicious texts. It keeps your columns and adds the type, its probability, whether the model is
sure, the tactics and the campaign number that `campaigns` uses:

```
$ scamtriage sort inbox.csv --out sorted.csv
     2 banking
     1 hey mum/dad
     1 delivery
     1 not sure, for a person to read
     1 without words
saved sorted.csv
```

`sort` and `campaigns` read a CSV as Excel saves it, also with semicolons or in the Windows code page,
and the file they write opens in Excel with every letter intact.

Everything runs on your computer. No message is sent anywhere.

## How it works

| Module | Responsibility |
| --- | --- |
| `data.py` | Download, verify, keep English reports and the eight types |
| `clean.py` | Replace links, phone numbers and e-mail addresses with one token each, undo disguised letters |
| `campaigns.py` | Link texts with similar wording, number the groups by size |
| `model.py` | Word and letter features, one model for the type, one per tactic, the reasons |
| `evaluate.py` | Cross-validation with and without copies on both sides |
| `advice.py` | What to do next, written by hand |

- **The reasons are the model.** It is linear, so the words shown are the ones that added most to the
  score, not an explanation made up afterwards.
- **Disguises are undone first.** "Your bаnk" with a Cyrillic а reads the same as "Your bank", and
  so do "päypal" and a word broken up by invisible characters. A link that someone made harmless
  before passing it on, such as `hxxps://example[.]com`, still counts as a link.
- **Rare types count.** "Hey mum" texts are 1 in 286 reports. Weighting keeps the model from ignoring
  them.
- **A code comes first.** When a message is about a sign-in or payment code, as 395 of the reports
  are, `check` begins with the advice to give it to nobody. That includes "I sent you my code by
  mistake, can you pass it on", which is how WhatsApp accounts are taken over.
- **It says when it is unsure.** Under 60% it prints "Not sure", and it warns when most words are new
  to it, which is what happens with a text that is not in English. It is never sure of one or two
  words: "hi" alone used to be a wrong number with 99%. The unseen campaigns have 52 texts that
  short where the chance was above 60%, and 41 of those were right.

## What it will not do

Tell you a message is safe. For that a model has to learn from genuine messages too, and the public
collections of those are old personal texts. Of the 4,827 genuine messages in the
[UCI collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 28 mention a bank, a
delivery or a code. A model trained on that pair learns that the word "bank" means scam, scores well,
and then flags every real message from your bank.

## Limits

- The labels were written by a language model. The authors checked 150 messages against people and
  report an agreement (Cohen's kappa) of 0.93 for the type and 0.7 for the tactics. People agreed with
  each other at 0.94 and 0.85.
- A reported text is not always a scam. Some are only unwanted adverts, which is what the type "spam"
  is for.
- English only. Roman Urdu, for example, gets the warning that most words are new to the model. Of the reports whose phone network is known, about half come from India, followed by
  the US, the UK and Australia. A scam that is common elsewhere may land in "others".
- Two tactics are too rare to learn: "herd" (233 texts) is mostly missed and "dishonesty" (79) always.

## Data

[Smishing dataset](https://github.com/reportsmishing/Smishing-Dataset-IMC25) by Sharad Agarwal,
Antonis Papasavva, Guillermo Suarez-Tangil and Marie Vasek, CC BY 4.0, published with
["Fishing for Smishing"](https://doi.org/10.1145/3730567.3764431) (IMC 2025). `download` fetches one
fixed version from the authors' repository. The data is not part of this repo.

## License

MIT
