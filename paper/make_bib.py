"""Build paper/refs.bib. arXiv entries: title/authors/year fetched from the arXiv API (exact).
Venue fields come from the arXiv 'comments' or are marked % VERIFY. Entries without % VERIFY were checked;
every % VERIFY entry must be opened and confirmed by the author before citing (arXiv bans unchecked references).
ISCA asks to cite the peer-reviewed version when one exists, so those entries use @inproceedings/@article."""
import urllib.request, xml.etree.ElementTree as ET, re, textwrap

# key: (arxiv id, entrytype, venue fields, verified?)
ARX = {
 "javed2023svarah": ("2305.15760", "inproceedings", {"booktitle": "Proc. Interspeech", "pages": "5087--5091"}, True),
 "snyder2015musan": ("1510.08484", "misc", {"howpublished": "arXiv:1510.08484"}, True),
 "schroeter2023deepfilternet": ("2305.08227", "inproceedings", {"booktitle": "Proc. Interspeech (Show and Tell)", "pages": "2008--2009", "author": "Hendrik Schr{\\\"o}ter and Alberto N. Escalante-B. and Tobias Rosenkranz and Andreas Maier"}, True),  # author order as in the ISCA Archive
 "defossez2020demucs": ("2006.12847", "inproceedings", {"booktitle": "Proc. Interspeech", "year": "2020", "pages": "3291--3295", "author": "Alexandre D{\\'e}fossez and Gabriel Synnaeve and Yossi Adi"}, True),
 "sainburg2024noisereduce": ("2412.17851", "article", {"journal": "Scientific Reports", "year": "2025", "volume": "15", "pages": "30905", "title": "{Domain general noise reduction for time series signals with Noisereduce}"}, True),  # Crossref doi 10.1038/s41598-025-13108-x
 "radford2023whisper": ("2212.04356", "inproceedings", {"booktitle": "Proc. International Conference on Machine Learning (ICML)", "year": "2023", "series": "PMLR", "volume": "202", "pages": "28492--28518"}, True),
 "xu2023tdt": ("2304.06795", "inproceedings", {"booktitle": "Proc. International Conference on Machine Learning (ICML)", "series": "PMLR", "volume": "202", "pages": "38462--38484"}, True),
 "rekesh2023fastconformer": ("2305.05084", "inproceedings", {"booktitle": "Proc. IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)", "year": "2023", "pages": "1--8"}, True),  # Crossref doi 10.1109/ASRU57964.2023.10389701
 "sekoyan2025canary": ("2509.14128", "misc", {"howpublished": "arXiv:2509.14128"}, True),
 "park2025sortformer": ("2409.06656", "inproceedings", {"booktitle": "Proc. International Conference on Machine Learning (ICML)", "year": "2025", "series": "PMLR", "volume": "267", "pages": "48153--48169"}, True),
 "medennikov2025streaming": ("2507.18446", "inproceedings", {"booktitle": "Proc. Interspeech", "year": "2025", "pages": "5238--5242"}, True),
 "plaquet2023powerset": ("2310.13025", "inproceedings", {"booktitle": "Proc. Interspeech", "pages": "3222--3226"}, True),
 "huo2026where": ("2607.11157", "misc", {"howpublished": "arXiv:2607.11157"}, True),
 "islam2026samaudio": ("2603.04710", "misc", {"howpublished": "arXiv:2603.04710"}, True),
 "wang2024bridge": ("2406.12699", "misc", {"howpublished": "arXiv:2406.12699"}, True),
 "cui2025bridge": ("2501.02452", "inproceedings", {"booktitle": "Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)", "year": "2025"}, True),  # arXiv journal ref ICASSP 2025
 "iwamoto2022artifacts": ("2201.06685", "inproceedings", {"booktitle": "Proc. Interspeech", "year": "2022", "pages": "5418--5422"}, True),  # ISCA archive iwamoto22_interspeech
 "sato2022enhance": ("2201.03881", "inproceedings", {"booktitle": "Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)", "pages": "6287--6291"}, True),  # arXiv journal ref
 "khan2025classroom": ("2505.10879", "inproceedings", {"booktitle": "Proc. International Conference on Educational Data Mining (EDM)", "year": "2025", "pages": "473--481"}, True),  # EDM 2025 short paper 199
 "chondhekar2025denoising": ("2512.17562", "misc", {"howpublished": "arXiv:2512.17562"}, True),
 "li2026observation": ("2602.20967", "inproceedings", {"booktitle": "Proc. Interspeech", "year": "2026", "pages": "3138--3143"}, True),
 "deoliveira2026toogood": ("2605.12107", "inproceedings", {"booktitle": "Proc. Interspeech", "year": "2026", "pages": "2567--2572", "title": "{Too Good to Be True: A Study on Modern Automatic Speech Recognition Systems for the Evaluation of Speech Enhancement}"}, True),  # ISCA oliveira26b_interspeech
 "baranski2025hallucinations": ("2501.11378", "inproceedings", {"booktitle": "Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)"}, True),
 "wang2025calmwhisper": ("2505.12969", "inproceedings", {"booktitle": "Proc. Interspeech"}, True),
 "leroux2019sisdr": ("1811.02508", "inproceedings", {"booktitle": "Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)", "year": "2019", "pages": "626--630", "title": "{SDR -- Half-baked or Well Done?}", "author": "Jonathan {Le Roux} and Scott Wisdom and Hakan Erdogan and John R. Hershey"}, True),
 "reddy2022dnsmos": ("2110.01763", "inproceedings", {"booktitle": "Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)", "year": "2022", "pages": "886--890"}, True),
 "landini2022vbx": ("2012.14952", "article", {"journal": "Computer Speech \\& Language", "year": "2022", "volume": "71", "pages": "101254"}, True),
}
MANUAL = r"""
% ---- Not on arXiv. Checked 18 Nov 2026 against ISCA Archive, Crossref (IEEE/Elsevier/Springer DOIs) and itu.int. ----
@inproceedings{carletta2006ami,
  author    = {Jean Carletta and Simone Ashby and Sebastien Bourban and Mike Flynn and Mael Guillemot and Thomas Hain and Jaroslav Kadlec and Vasilis Karaiskos and Wessel Kraaij and Melissa Kronenthal and Guillaume Lathoud and Mike Lincoln and Agnes Lisowska and Iain McCowan and Wilfried Post and Dennis Reidsma and Pierre Wellner},
  title     = {The {AMI} Meeting Corpus: A Pre-announcement},
  booktitle = {Machine Learning for Multimodal Interaction (MLMI)},
  series    = {Lecture Notes in Computer Science},
  volume    = {3869},
  pages     = {28--39},
  publisher = {Springer},
  year      = {2006}
}
@inproceedings{bredin2023pyannote,
  author    = {Herv{\'e} Bredin},
  title     = {pyannote.audio 2.1 Speaker Diarization Pipeline: Principle, Benchmark, and Recipe},
  booktitle = {Proc. Interspeech},
  pages     = {1983--1987},
  year      = {2023}
}
@inproceedings{bredin2017metrics,
  author    = {Herv{\'e} Bredin},
  title     = {pyannote.metrics: A Toolkit for Reproducible Evaluation, Diagnostic, and Error Analysis of Speaker Diarization Systems},
  booktitle = {Proc. Interspeech},
  pages     = {3587--3591},
  year      = {2017}
}
@inproceedings{bisani2004bootstrap,
  author    = {Maximilian Bisani and Hermann Ney},
  title     = {Bootstrap Estimates for Confidence Intervals in {ASR} Performance Evaluation},
  booktitle = {Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {I-409--I-412},
  year      = {2004}
}
@article{taal2011stoi,
  author  = {Cees H. Taal and Richard C. Hendriks and Richard Heusdens and Jesper Jensen},
  title   = {An Algorithm for Intelligibility Prediction of Time--Frequency Weighted Noisy Speech},
  journal = {IEEE Transactions on Audio, Speech, and Language Processing},
  volume  = {19},
  number  = {7},
  pages   = {2125--2136},
  year    = {2011}
}
@inproceedings{rix2001pesq,
  author    = {Antony W. Rix and John G. Beerends and Michael P. Hollier and Andries P. Hekstra},
  title     = {Perceptual Evaluation of Speech Quality ({PESQ}) -- A New Method for Speech Quality Assessment of Telephone Networks and Codecs},
  booktitle = {Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {749--752},
  year      = {2001}
}
@article{vincent2006bsseval,
  author  = {Emmanuel Vincent and R{\'e}mi Gribonval and C{\'e}dric F{\'e}votte},
  title   = {Performance Measurement in Blind Audio Source Separation},
  journal = {IEEE Transactions on Audio, Speech, and Language Processing},
  volume  = {14},
  number  = {4},
  pages   = {1462--1469},
  year    = {2006}
}
@misc{itu2023bs1770,
  author       = {{ITU-R}},
  title        = {Recommendation {ITU-R} {BS.1770-5}: Algorithms to Measure Audio Programme Loudness and True-Peak Audio Level},
  howpublished = {International Telecommunication Union},
  month        = nov,
  year         = {2023}
}
% Published version of arXiv 2204.12092 ("Mask scalar prediction ..."), cited by its IEEE SLT 2022 title
% (aminer / IEEE SLT 2022 listing; workshop held Jan 2023, proceedings 2023).
@inproceedings{sun2018dihard,
  author    = {Lei Sun and Jun Du and Chao Jiang and Xueyang Zhang and Shan He and Bing Yin and Chin-Hui Lee},
  title     = {{Speaker Diarization with Enhancing Speech for the First DIHARD Challenge}},
  booktitle = {Proc. Interspeech},
  year      = {2018},
  pages     = {2793--2797}
}
@inproceedings{narayanan2022maskscalar,
  author    = {Arun Narayanan and James Walker and Sankaran Panchapagesan and Nathan Howard and Yuma Koizumi},
  title     = {{Learning Mask Scalars for Improved Robust Automatic Speech Recognition}},
  booktitle = {Proc. IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2023},
  pages     = {317--323}
}
% Software (no paper). Versions as used in the experiments (results/env/pip-*.txt).
@misc{faster-whisper,
  author       = {{SYSTRAN}},
  title        = {faster-whisper (version 1.2.1)},
  howpublished = {\url{https://github.com/SYSTRAN/faster-whisper}}
}
@misc{resemble-enhance,
  author       = {{Resemble AI}},
  title        = {Resemble-Enhance (version 0.0.1)},
  howpublished = {\url{https://github.com/resemble-ai/resemble-enhance}}
}
"""

ids = ",".join(v[0] for v in ARX.values())
xml = urllib.request.urlopen(f"https://export.arxiv.org/api/query?id_list={ids}&max_results=60", timeout=60).read()
ns = {"a": "http://www.w3.org/2005/Atom"}
meta = {}
for e in ET.fromstring(xml).findall("a:entry", ns):
    aid = re.sub(r"v\d+$", "", e.find("a:id", ns).text.split("/abs/")[-1])
    meta[aid] = {"title": " ".join(e.find("a:title", ns).text.split()),
                 "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
                 "year": e.find("a:published", ns).text[:4]}

ACC = {"ö": r'{\"o}', "ü": r'{\"u}', "ä": r'{\"a}', "Ö": r'{\"O}', "Ü": r'{\"U}', "Ä": r'{\"A}',
       "é": r"{\'e}", "è": r"{\`e}", "á": r"{\'a}", "à": r"{\`a}", "í": r"{\'i}", "ó": r"{\'o}",
       "ú": r"{\'u}", "ñ": r"{\~n}", "ç": r"{\c c}", "ł": r"{\l}", "ø": r"{\o}", "å": r"{\aa}",
       "č": r"{\v c}", "ń": r"{\'n}", "ś": r"{\'s}", "ć": r"{\'c}", "š": r"{\v s}", "ž": r"{\v z}", "ř": r"{\v r}", "ß": r"{\ss}", "–": "--", "—": "---"}

def ascii_tex(s):
    """Interspeech kit: ASCII only, so accented letters become LaTeX accent commands."""
    return "".join(ACC.get(ch, ch) for ch in s)

def esc(s):
    return ascii_tex(s.replace("&", r"\&").replace("%", r"\%"))

out = ["% Generated by paper/make_bib.py. arXiv entries: exact metadata from the arXiv API.",
       "% Entries marked % VERIFY: open the paper and confirm venue/year/pages before citing.", ""]
for key, (aid, typ, extra, ok) in ARX.items():
    m = meta[aid]
    fields = {"author": ascii_tex(" and ".join(m["authors"])), "title": "{" + esc(m["title"]) + "}", "year": m["year"]}
    fields.update(extra)
    fields["note"] = None  # published papers: venue only (shorter); arXiv-only papers keep howpublished
    if not ok:
        out.append(f"% VERIFY: venue and year (from arXiv comments / memory); confirm in the published version.")
    out.append(f"@{typ}{{{key},")
    out += [f"  {k:<12}= {{{v}}}," for k, v in fields.items() if v]
    out[-1] = out[-1].rstrip(",")
    out += ["}", ""]
# Shorter references (standard IEEE abbreviations; no citation removed).
SHORT = {
    "Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)": "Proc. ICASSP",
    "Proc. International Conference on Machine Learning (ICML)": "Proc. ICML",
    "Proc. IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)": "Proc. ASRU",
    "Proc. International Conference on Educational Data Mining (EDM)": "Proc. EDM",
    "IEEE Transactions on Audio, Speech, and Language Processing": "IEEE Trans. Audio, Speech, Lang. Process.",
    "IEEE/ACM Transactions on Audio, Speech, and Language Processing": "IEEE/ACM Trans. Audio, Speech, Lang. Process.",
    "Machine Learning for Multimodal Interaction (MLMI)": "Proc. MLMI",
    "Proc. IEEE Spoken Language Technology Workshop (SLT)": "Proc. IEEE SLT",
    "Proc. International Conference on Educational Data Mining (EDM)": "Proc. EDM",
}
# IEEEtran control entry: more than 3 authors -> first author et al.
CTL = """@IEEEtranBSTCTL{IEEEexample:BSTcontrol,
  CTLuse_forced_etal       = {yes},
  CTLmax_names_forced_etal = {2},
  CTLnames_show_etal       = {1}
}
"""
text = "\n".join(out) + MANUAL
for a, b in SHORT.items():
    text = text.replace(a, b)
open("refs.bib", "w").write(CTL + "\n" + text)
print("refs.bib:", len(ARX), "arXiv entries +", MANUAL.count("@"), "manual entries;",
      sum(1 for v in ARX.values() if not v[3]) + MANUAL.count("% VERIFY"), "marked VERIFY")
