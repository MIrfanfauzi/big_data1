# -*- coding: utf-8 -*-
"""Indonesian geographic normalization and aggregation utilities.

Maps raw Indonesian job-posting locations (provinces, cities, regencies,
and Jabodetabek/Bandung/Surabaya/Semarang/Yogyakarta/Denpasar districts)
to normalized ``(province, city_clean, lat, lon)`` and produces province-level
summaries for Streamlit maps and Tableau Desktop exports.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

FALLBACK_LABEL = "Indonesia / Remote / Unknown"
FALLBACK_COORDS: Tuple[float, float] = (-2.5489, 118.0149)

# Representative (lat, lon) per Indonesian province
PROVINCE_COORDS: Dict[str, Tuple[float, float]] = {
    "Aceh": (5.5483, 95.3238),
    "Sumatera Utara": (3.5952, 98.6722),
    "Sumatera Barat": (-0.9471, 100.4172),
    "Riau": (0.5071, 101.4478),
    "Kepulauan Riau": (1.0456, 104.0305),
    "Jambi": (-1.6101, 103.6131),
    "Sumatera Selatan": (-2.9761, 104.7754),
    "Bangka Belitung": (-2.1316, 106.1169),
    "Bengkulu": (-3.7928, 102.2608),
    "Lampung": (-5.4292, 105.2610),
    "Jakarta Raya": (-6.2088, 106.8456),
    "Banten": (-6.1783, 106.6319),
    "Jawa Barat": (-6.9175, 107.6191),
    "Jawa Tengah": (-6.9667, 110.4167),
    "DI Yogyakarta": (-7.7956, 110.3695),
    "Jawa Timur": (-7.2575, 112.7521),
    "Bali": (-8.6705, 115.2126),
    "Nusa Tenggara Barat": (-8.5833, 116.1167),
    "Nusa Tenggara Timur": (-10.1772, 123.6070),
    "Kalimantan Barat": (-0.0263, 109.3425),
    "Kalimantan Tengah": (-2.2136, 113.9108),
    "Kalimantan Selatan": (-3.3194, 114.5908),
    "Kalimantan Timur": (-0.5022, 117.1536),
    "Kalimantan Utara": (2.8375, 117.3653),
    "Sulawesi Utara": (1.4748, 124.8421),
    "Gorontalo": (0.5435, 123.0568),
    "Sulawesi Tengah": (-0.8917, 119.8707),
    "Sulawesi Barat": (-2.6775, 118.8861),
    "Sulawesi Selatan": (-5.1477, 119.4327),
    "Sulawesi Tenggara": (-3.9985, 122.5129),
    "Maluku": (-3.6954, 128.1814),
    "Maluku Utara": (0.7893, 127.3842),
    "Papua": (-2.5916, 140.6690),
    "Papua Barat": (-0.8615, 134.0620),
    "Papua Selatan": (-8.4932, 140.4018),
    "Papua Tengah": (-3.3667, 135.4833),
    "Papua Pegunungan": (-4.0833, 138.9500),
    "Papua Barat Daya": (-0.8762, 131.2558),
}

PROVINCE_TO_REGION: Dict[str, str] = {
    "Aceh": "Sumatera",
    "Sumatera Utara": "Sumatera",
    "Sumatera Barat": "Sumatera",
    "Riau": "Sumatera",
    "Kepulauan Riau": "Sumatera",
    "Jambi": "Sumatera",
    "Sumatera Selatan": "Sumatera",
    "Bangka Belitung": "Sumatera",
    "Bengkulu": "Sumatera",
    "Lampung": "Sumatera",
    "Jakarta Raya": "Jawa",
    "Banten": "Jawa",
    "Jawa Barat": "Jawa",
    "Jawa Tengah": "Jawa",
    "DI Yogyakarta": "Jawa",
    "Jawa Timur": "Jawa",
    "Bali": "Bali & Nusa Tenggara",
    "Nusa Tenggara Barat": "Bali & Nusa Tenggara",
    "Nusa Tenggara Timur": "Bali & Nusa Tenggara",
    "Kalimantan Barat": "Kalimantan",
    "Kalimantan Tengah": "Kalimantan",
    "Kalimantan Selatan": "Kalimantan",
    "Kalimantan Timur": "Kalimantan",
    "Kalimantan Utara": "Kalimantan",
    "Sulawesi Utara": "Sulawesi",
    "Gorontalo": "Sulawesi",
    "Sulawesi Tengah": "Sulawesi",
    "Sulawesi Barat": "Sulawesi",
    "Sulawesi Selatan": "Sulawesi",
    "Sulawesi Tenggara": "Sulawesi",
    "Maluku": "Maluku & Papua",
    "Maluku Utara": "Maluku & Papua",
    "Papua": "Maluku & Papua",
    "Papua Barat": "Maluku & Papua",
    "Papua Selatan": "Maluku & Papua",
    "Papua Tengah": "Maluku & Papua",
    "Papua Pegunungan": "Maluku & Papua",
    "Papua Barat Daya": "Maluku & Papua",
}


def get_region(province: str) -> str:
    """Map an Indonesian province name to its 6-region island group."""
    return PROVINCE_TO_REGION.get(province, FALLBACK_LABEL)

# Province aliases (lowercase -> canonical province name)
PROVINCE_ALIASES: List[Tuple[str, str]] = [
    ("papua barat daya", "Papua Barat Daya"),
    ("papua pegunungan", "Papua Pegunungan"),
    ("papua selatan", "Papua Selatan"),
    ("papua tengah", "Papua Tengah"),
    ("papua barat", "Papua Barat"),
    ("kepulauan bangka belitung", "Bangka Belitung"),
    ("kep. bangka belitung", "Bangka Belitung"),
    ("bangka belitung", "Bangka Belitung"),
    ("kepulauan riau", "Kepulauan Riau"),
    ("kep. riau", "Kepulauan Riau"),
    ("daerah istimewa yogyakarta", "DI Yogyakarta"),
    ("di yogyakarta", "DI Yogyakarta"),
    ("d.i. yogyakarta", "DI Yogyakarta"),
    ("dki jakarta", "Jakarta Raya"),
    ("jakarta raya", "Jakarta Raya"),
    ("nusa tenggara barat", "Nusa Tenggara Barat"),
    ("nusa tenggara timur", "Nusa Tenggara Timur"),
    ("kalimantan barat", "Kalimantan Barat"),
    ("kalimantan tengah", "Kalimantan Tengah"),
    ("kalimantan selatan", "Kalimantan Selatan"),
    ("kalimantan timur", "Kalimantan Timur"),
    ("kalimantan utara", "Kalimantan Utara"),
    ("sulawesi utara", "Sulawesi Utara"),
    ("sulawesi tengah", "Sulawesi Tengah"),
    ("sulawesi barat", "Sulawesi Barat"),
    ("sulawesi selatan", "Sulawesi Selatan"),
    ("sulawesi tenggara", "Sulawesi Tenggara"),
    ("sumatera utara", "Sumatera Utara"),
    ("sumatera barat", "Sumatera Barat"),
    ("sumatera selatan", "Sumatera Selatan"),
    ("maluku utara", "Maluku Utara"),
    ("jawa barat", "Jawa Barat"),
    ("jawa tengah", "Jawa Tengah"),
    ("jawa timur", "Jawa Timur"),
    ("gorontalo", "Gorontalo"),
    ("bengkulu", "Bengkulu"),
    ("lampung", "Lampung"),
    ("banten", "Banten"),
    ("maluku", "Maluku"),
    ("jambi", "Jambi"),
    ("papua", "Papua"),
    ("aceh", "Aceh"),
    ("riau", "Riau"),
    ("bali", "Bali"),
]

# Specific districts/cities/regencies (lowercase keyword -> (province, city_clean))
# Ordered from most specific to more general so multi-word names match first.
LOCATION_KEYWORDS: List[Tuple[str, str, str]] = [
    # --- DI Yogyakarta (Kemantren & Kapanewon prefixes are uniquely DIY) ---
    ("kemantren", "DI Yogyakarta", "Yogyakarta"),
    ("kapanewon", "DI Yogyakarta", "Sleman / Yogyakarta"),
    ("mantrijeron", "DI Yogyakarta", "Yogyakarta"),
    ("umbulharjo", "DI Yogyakarta", "Yogyakarta"),
    ("gondokusuman", "DI Yogyakarta", "Yogyakarta"),
    ("tegalrejo", "DI Yogyakarta", "Yogyakarta"),
    ("mergangsan", "DI Yogyakarta", "Yogyakarta"),
    ("kotagede", "DI Yogyakarta", "Yogyakarta"),
    ("wirobrajan", "DI Yogyakarta", "Yogyakarta"),
    ("danurejan", "DI Yogyakarta", "Yogyakarta"),
    ("gedongtengen", "DI Yogyakarta", "Yogyakarta"),
    ("gondomanan", "DI Yogyakarta", "Yogyakarta"),
    ("jetis", "DI Yogyakarta", "Yogyakarta"),
    ("sleman", "DI Yogyakarta", "Sleman"),
    ("mlati", "DI Yogyakarta", "Sleman"),
    ("ngaglik", "DI Yogyakarta", "Sleman"),
    ("prambanan", "DI Yogyakarta", "Sleman"),
    ("bantul", "DI Yogyakarta", "Bantul"),
    ("kulon progo", "DI Yogyakarta", "Kulon Progo"),
    ("gunungkidul", "DI Yogyakarta", "Gunungkidul"),
    ("yogyakarta", "DI Yogyakarta", "Yogyakarta"),

    # --- Jakarta Raya (Kota Adm. & Kecamatan) ---
    ("jakarta selatan", "Jakarta Raya", "Jakarta Selatan"),
    ("jakarta pusat", "Jakarta Raya", "Jakarta Pusat"),
    ("jakarta barat", "Jakarta Raya", "Jakarta Barat"),
    ("jakarta utara", "Jakarta Raya", "Jakarta Utara"),
    ("jakarta timur", "Jakarta Raya", "Jakarta Timur"),
    ("kepulauan seribu", "Jakarta Raya", "Kepulauan Seribu"),
    ("kebayoran baru", "Jakarta Raya", "Jakarta Selatan"),
    ("kebayoran lama", "Jakarta Raya", "Jakarta Selatan"),
    ("kebayoran", "Jakarta Raya", "Jakarta Selatan"),
    ("mampang prapatan", "Jakarta Raya", "Jakarta Selatan"),
    ("pasar minggu", "Jakarta Raya", "Jakarta Selatan"),
    ("cilandak", "Jakarta Raya", "Jakarta Selatan"),
    ("tebet", "Jakarta Raya", "Jakarta Selatan"),
    ("setiabudi", "Jakarta Raya", "Jakarta Selatan"),
    ("jagakarsa", "Jakarta Raya", "Jakarta Selatan"),
    ("pesanggrahan", "Jakarta Raya", "Jakarta Selatan"),
    ("pancoran", "Jakarta Raya", "Jakarta Selatan"),
    ("grogol petamburan", "Jakarta Raya", "Jakarta Barat"),
    ("grogol", "Jakarta Raya", "Jakarta Barat"),
    ("kebon jeruk", "Jakarta Raya", "Jakarta Barat"),
    ("cengkareng", "Jakarta Raya", "Jakarta Barat"),
    ("kembangan", "Jakarta Raya", "Jakarta Barat"),
    ("kalideres", "Jakarta Raya", "Jakarta Barat"),
    ("taman sari", "Jakarta Raya", "Jakarta Barat"),
    ("palmerah", "Jakarta Raya", "Jakarta Barat"),
    ("tambora", "Jakarta Raya", "Jakarta Barat"),
    ("tanah abang", "Jakarta Raya", "Jakarta Pusat"),
    ("cempaka putih", "Jakarta Raya", "Jakarta Pusat"),
    ("sawah besar", "Jakarta Raya", "Jakarta Pusat"),
    ("johar baru", "Jakarta Raya", "Jakarta Pusat"),
    ("kemayoran", "Jakarta Raya", "Jakarta Pusat"),
    ("menteng", "Jakarta Raya", "Jakarta Pusat"),
    ("gambir", "Jakarta Raya", "Jakarta Pusat"),
    ("senen", "Jakarta Raya", "Jakarta Pusat"),
    ("kelapa gading", "Jakarta Raya", "Jakarta Utara"),
    ("tanjung priok", "Jakarta Raya", "Jakarta Utara"),
    ("penjaringan", "Jakarta Raya", "Jakarta Utara"),
    ("pademangan", "Jakarta Raya", "Jakarta Utara"),
    ("cilincing", "Jakarta Raya", "Jakarta Utara"),
    ("koja", "Jakarta Raya", "Jakarta Utara"),
    ("duren sawit", "Jakarta Raya", "Jakarta Timur"),
    ("pasar rebo", "Jakarta Raya", "Jakarta Timur"),
    ("pulo gadung", "Jakarta Raya", "Jakarta Timur"),
    ("pulogadung", "Jakarta Raya", "Jakarta Timur"),
    ("kramat jati", "Jakarta Raya", "Jakarta Timur"),
    ("kramatjati", "Jakarta Raya", "Jakarta Timur"),
    ("jatinegara", "Jakarta Raya", "Jakarta Timur"),
    ("matraman", "Jakarta Raya", "Jakarta Timur"),
    ("ciracas", "Jakarta Raya", "Jakarta Timur"),
    ("cipayung", "Jakarta Raya", "Jakarta Timur"),
    ("makasar", "Jakarta Raya", "Jakarta Timur"),
    ("cakung", "Jakarta Raya", "Jakarta Timur"),
    ("jakarta", "Jakarta Raya", "Jakarta"),

    # --- Banten (Tangerang, Tangsel, Serang, Cilegon, Lebak, Pandeglang) ---
    ("tangerang selatan", "Banten", "Tangerang Selatan"),
    ("pondok aren", "Banten", "Tangerang Selatan"),
    ("pamulang", "Banten", "Tangerang Selatan"),
    ("serpong", "Banten", "Tangerang Selatan"),
    ("ciputat", "Banten", "Tangerang Selatan"),
    ("kelapa dua", "Banten", "Tangerang"),
    ("pagedangan", "Banten", "Tangerang"),
    ("karang tengah", "Banten", "Tangerang"),
    ("pasar kemis", "Banten", "Tangerang"),
    ("jatiuwung", "Banten", "Tangerang"),
    ("teluknaga", "Banten", "Tangerang"),
    ("batuceper", "Banten", "Tangerang"),
    ("neglasari", "Banten", "Tangerang"),
    ("tigaraksa", "Banten", "Tangerang"),
    ("karawaci", "Banten", "Tangerang"),
    ("cipondoh", "Banten", "Tangerang"),
    ("pakuhaji", "Banten", "Tangerang"),
    ("balaraja", "Banten", "Tangerang"),
    ("panongan", "Banten", "Tangerang"),
    ("kosambi", "Banten", "Tangerang"),
    ("cibodas", "Banten", "Tangerang"),
    ("cisauk", "Banten", "Tangerang"),
    ("cikupa", "Banten", "Tangerang"),
    ("periuk", "Banten", "Tangerang"),
    ("pinang", "Banten", "Tangerang"),
    ("benda", "Banten", "Tangerang"),
    ("curug", "Banten", "Tangerang"),
    ("legok", "Banten", "Tangerang"),
    ("ciledug", "Banten", "Tangerang"),
    ("sindang jaya", "Banten", "Tangerang"),
    ("sepatan", "Banten", "Tangerang"),
    ("rajeg", "Banten", "Tangerang"),
    ("tangerang", "Banten", "Tangerang"),
    ("citangkil", "Banten", "Cilegon"),
    ("cilegon", "Banten", "Cilegon"),
    ("cikande", "Banten", "Serang"),
    ("serang", "Banten", "Serang"),
    ("pandeglang", "Banten", "Pandeglang"),
    ("lebak", "Banten", "Lebak"),

    # --- Jawa Barat (Bekasi, Bogor, Depok, Karawang, Bandung, Cirebon, dll) ---
    ("cikarang pusat", "Jawa Barat", "Bekasi"),
    ("cikarang", "Jawa Barat", "Bekasi"),
    ("bantar gebang", "Jawa Barat", "Bekasi"),
    ("pondok melati", "Jawa Barat", "Bekasi"),
    ("mustika jaya", "Jawa Barat", "Bekasi"),
    ("jatisampurna", "Jawa Barat", "Bekasi"),
    ("pondok gede", "Jawa Barat", "Bekasi"),
    ("tarumajaya", "Jawa Barat", "Bekasi"),
    ("rawalumbu", "Jawa Barat", "Bekasi"),
    ("jatiasih", "Jawa Barat", "Bekasi"),
    ("tambun", "Jawa Barat", "Bekasi"),
    ("bekasi", "Jawa Barat", "Bekasi"),
    ("babakan madang", "Jawa Barat", "Bogor"),
    ("gunung putri", "Jawa Barat", "Bogor"),
    ("gunung sindur", "Jawa Barat", "Bogor"),
    ("tajur halang", "Jawa Barat", "Bogor"),
    ("klapanunggal", "Jawa Barat", "Bogor"),
    ("tanah sareal", "Jawa Barat", "Bogor"),
    ("megamendung", "Jawa Barat", "Bogor"),
    ("citeureup", "Jawa Barat", "Bogor"),
    ("cileungsi", "Jawa Barat", "Bogor"),
    ("cibinong", "Jawa Barat", "Bogor"),
    ("sukaraja", "Jawa Barat", "Bogor"),
    ("ciomas", "Jawa Barat", "Bogor"),
    ("bogor", "Jawa Barat", "Bogor"),
    ("pancoran mas", "Jawa Barat", "Depok"),
    ("bojongsari", "Jawa Barat", "Depok"),
    ("sukmajaya", "Jawa Barat", "Depok"),
    ("cimanggis", "Jawa Barat", "Depok"),
    ("sawangan", "Jawa Barat", "Depok"),
    ("cinere", "Jawa Barat", "Depok"),
    ("tapos", "Jawa Barat", "Depok"),
    ("limo", "Jawa Barat", "Depok"),
    ("beji", "Jawa Barat", "Depok"),
    ("depok", "Jawa Barat", "Depok"),
    ("telukjambe", "Jawa Barat", "Karawang"),
    ("cikampek", "Jawa Barat", "Karawang"),
    ("karawang", "Jawa Barat", "Karawang"),
    ("ciampel", "Jawa Barat", "Karawang"),
    ("klari", "Jawa Barat", "Karawang"),
    ("babakan ciparay", "Jawa Barat", "Bandung"),
    ("cibeunying", "Jawa Barat", "Bandung"),
    ("kiaracondong", "Jawa Barat", "Bandung"),
    ("astana anyar", "Jawa Barat", "Bandung"),
    ("batununggal", "Jawa Barat", "Bandung"),
    ("dayeuhkolot", "Jawa Barat", "Bandung"),
    ("arcamanik", "Jawa Barat", "Bandung"),
    ("padalarang", "Jawa Barat", "Bandung Barat"),
    ("rancasari", "Jawa Barat", "Bandung"),
    ("baleendah", "Jawa Barat", "Bandung"),
    ("buahbatu", "Jawa Barat", "Bandung"),
    ("antapani", "Jawa Barat", "Bandung"),
    ("gedebage", "Jawa Barat", "Bandung"),
    ("margaasih", "Jawa Barat", "Bandung"),
    ("margahayu", "Jawa Barat", "Bandung"),
    ("bojongloa", "Jawa Barat", "Bandung"),
    ("sukajadi", "Jawa Barat", "Bandung"),
    ("lengkong", "Jawa Barat", "Bandung"),
    ("ngamprah", "Jawa Barat", "Bandung Barat"),
    ("katapang", "Jawa Barat", "Bandung"),
    ("cileunyi", "Jawa Barat", "Bandung"),
    ("cicendo", "Jawa Barat", "Bandung"),
    ("coblong", "Jawa Barat", "Bandung"),
    ("cidadap", "Jawa Barat", "Bandung"),
    ("lembang", "Jawa Barat", "Bandung Barat"),
    ("soreang", "Jawa Barat", "Bandung"),
    ("andir", "Jawa Barat", "Bandung"),
    ("regol", "Jawa Barat", "Bandung"),
    ("bandung", "Jawa Barat", "Bandung"),
    ("cimahi", "Jawa Barat", "Cimahi"),
    ("jatinangor", "Jawa Barat", "Sumedang"),
    ("sumedang", "Jawa Barat", "Sumedang"),
    ("arjawinangun", "Jawa Barat", "Cirebon"),
    ("kesambi", "Jawa Barat", "Cirebon"),
    ("cirebon", "Jawa Barat", "Cirebon"),
    ("tasikmalaya", "Jawa Barat", "Tasikmalaya"),
    ("cipedes", "Jawa Barat", "Tasikmalaya"),
    ("purwakarta", "Jawa Barat", "Purwakarta"),
    ("sukabumi", "Jawa Barat", "Sukabumi"),
    ("indramayu", "Jawa Barat", "Indramayu"),
    ("cianjur", "Jawa Barat", "Cianjur"),
    ("subang", "Jawa Barat", "Subang"),
    ("garut", "Jawa Barat", "Garut"),
    ("majalengka", "Jawa Barat", "Majalengka"),
    ("kuningan", "Jawa Barat", "Kuningan"),
    ("bojongsoang", "Jawa Barat", "Bandung"),
    ("ujung berung", "Jawa Barat", "Bandung"),
    ("cimenyan", "Jawa Barat", "Bandung"),
    ("weru", "Jawa Barat", "Cirebon"),
    ("banjar", "Jawa Barat", "Banjar"),
    ("setu", "Jawa Barat", "Bekasi"),

    # --- Jawa Timur (Surabaya, Sidoarjo, Malang, Gresik, Mojokerto, dll) ---
    ("suko manunggal", "Jawa Timur", "Surabaya"),
    ("dukuh pakis", "Jawa Timur", "Surabaya"),
    ("karang ploso", "Jawa Timur", "Malang"),
    ("lakarsantri", "Jawa Timur", "Surabaya"),
    ("tambaksari", "Jawa Timur", "Surabaya"),
    ("sambikerep", "Jawa Timur", "Surabaya"),
    ("krembangan", "Jawa Timur", "Surabaya"),
    ("tegalsari", "Jawa Timur", "Surabaya"),
    ("tenggilis", "Jawa Timur", "Surabaya"),
    ("asem rowo", "Jawa Timur", "Surabaya"),
    ("mulyorejo", "Jawa Timur", "Surabaya"),
    ("wonokromo", "Jawa Timur", "Surabaya"),
    ("wonocolo", "Jawa Timur", "Surabaya"),
    ("sukolilo", "Jawa Timur", "Surabaya"),
    ("gayungan", "Jawa Timur", "Surabaya"),
    ("genteng", "Jawa Timur", "Surabaya"),
    ("rungkut", "Jawa Timur", "Surabaya"),
    ("bubutan", "Jawa Timur", "Surabaya"),
    ("sawahan", "Jawa Timur", "Surabaya"),
    ("wiyung", "Jawa Timur", "Surabaya"),
    ("benowo", "Jawa Timur", "Surabaya"),
    ("tandes", "Jawa Timur", "Surabaya"),
    ("gubeng", "Jawa Timur", "Surabaya"),
    ("surabaya", "Jawa Timur", "Surabaya"),
    ("sidoarjo", "Jawa Timur", "Sidoarjo"),
    ("gedangan", "Jawa Timur", "Sidoarjo"),
    ("sukodono", "Jawa Timur", "Sidoarjo"),
    ("buduran", "Jawa Timur", "Sidoarjo"),
    ("taman", "Jawa Timur", "Sidoarjo"),
    ("candi", "Jawa Timur", "Sidoarjo"),
    ("waru", "Jawa Timur", "Sidoarjo"),
    ("kedungkandang", "Jawa Timur", "Malang"),
    ("lowokwaru", "Jawa Timur", "Malang"),
    ("singosari", "Jawa Timur", "Malang"),
    ("blimbing", "Jawa Timur", "Malang"),
    ("klojen", "Jawa Timur", "Malang"),
    ("malang", "Jawa Timur", "Malang"),
    ("sukun", "Jawa Timur", "Malang"),
    ("dau", "Jawa Timur", "Malang"),
    ("batu", "Jawa Timur", "Batu"),
    ("driyorejo", "Jawa Timur", "Gresik"),
    ("kebomas", "Jawa Timur", "Gresik"),
    ("manyar", "Jawa Timur", "Gresik"),
    ("gresik", "Jawa Timur", "Gresik"),
    ("magersari", "Jawa Timur", "Mojokerto"),
    ("mojokerto", "Jawa Timur", "Mojokerto"),
    ("banyuwangi", "Jawa Timur", "Banyuwangi"),
    ("tulungagung", "Jawa Timur", "Tulungagung"),
    ("probolinggo", "Jawa Timur", "Probolinggo"),
    ("bojonegoro", "Jawa Timur", "Bojonegoro"),
    ("sanan wetan", "Jawa Timur", "Blitar"),
    ("sanan kulon", "Jawa Timur", "Blitar"),
    ("blitar", "Jawa Timur", "Blitar"),
    ("pesantren", "Jawa Timur", "Kediri"),
    ("kediri", "Jawa Timur", "Kediri"),
    ("kaliwates", "Jawa Timur", "Jember"),
    ("kencong", "Jawa Timur", "Jember"),
    ("jember", "Jawa Timur", "Jember"),
    ("situbondo", "Jawa Timur", "Situbondo"),
    ("ponorogo", "Jawa Timur", "Ponorogo"),
    ("lamongan", "Jawa Timur", "Lamongan"),
    ("pasuruan", "Jawa Timur", "Pasuruan"),
    ("prigen", "Jawa Timur", "Pasuruan"),
    ("jombang", "Jawa Timur", "Jombang"),
    ("nganjuk", "Jawa Timur", "Nganjuk"),
    ("madiun", "Jawa Timur", "Madiun"),
    ("ngawi", "Jawa Timur", "Ngawi"),
    ("tuban", "Jawa Timur", "Tuban"),
    ("lumajang", "Jawa Timur", "Lumajang"),
    ("pamekasan", "Jawa Timur", "Pamekasan"),
    ("prajurit kulon", "Jawa Timur", "Mojokerto"),
    ("kepanjen kidul", "Jawa Timur", "Blitar"),
    ("junrejo", "Jawa Timur", "Batu"),
    ("magetan", "Jawa Timur", "Magetan"),
    ("manguharjo", "Jawa Timur", "Madiun"),
    ("pare", "Jawa Timur", "Kediri"),
    ("bangkalan", "Jawa Timur", "Bangkalan"),

    # --- Jawa Tengah (Semarang, Solo/Surakarta, Purwokerto, Tegal, Kudus, dll) ---
    ("gajah mungkur", "Jawa Tengah", "Semarang"),
    ("banyumanik", "Jawa Tengah", "Semarang"),
    ("pedurungan", "Jawa Tengah", "Semarang"),
    ("tembalang", "Jawa Tengah", "Semarang"),
    ("candisari", "Jawa Tengah", "Semarang"),
    ("gayamsari", "Jawa Tengah", "Semarang"),
    ("ngaliyan", "Jawa Tengah", "Semarang"),
    ("ungaran", "Jawa Tengah", "Semarang"),
    ("semarang", "Jawa Tengah", "Semarang"),
    ("mijen", "Jawa Tengah", "Semarang"),
    ("genuk", "Jawa Tengah", "Semarang"),
    ("pasarkliwon", "Jawa Tengah", "Surakarta"),
    ("banjarsari", "Jawa Tengah", "Surakarta"),
    ("surakarta", "Jawa Tengah", "Surakarta"),
    ("serengan", "Jawa Tengah", "Surakarta"),
    ("laweyan", "Jawa Tengah", "Surakarta"),
    ("jebres", "Jawa Tengah", "Surakarta"),
    ("solo", "Jawa Tengah", "Surakarta"),
    ("karanganyar", "Jawa Tengah", "Karanganyar"),
    ("kebakkramat", "Jawa Tengah", "Karanganyar"),
    ("colomadu", "Jawa Tengah", "Karanganyar"),
    ("jaten", "Jawa Tengah", "Karanganyar"),
    ("kartasura", "Jawa Tengah", "Sukoharjo"),
    ("sukoharjo", "Jawa Tengah", "Sukoharjo"),
    ("gatak", "Jawa Tengah", "Sukoharjo"),
    ("baki", "Jawa Tengah", "Sukoharjo"),
    ("purwokerto", "Jawa Tengah", "Purwokerto"),
    ("banyumas", "Jawa Tengah", "Banyumas"),
    ("sidorejo", "Jawa Tengah", "Salatiga"),
    ("tingkir", "Jawa Tengah", "Salatiga"),
    ("salatiga", "Jawa Tengah", "Salatiga"),
    ("temanggung", "Jawa Tengah", "Temanggung"),
    ("kaliwungu", "Jawa Tengah", "Kendal"),
    ("kendal", "Jawa Tengah", "Kendal"),
    ("banyudono", "Jawa Tengah", "Boyolali"),
    ("boyolali", "Jawa Tengah", "Boyolali"),
    ("muntilan", "Jawa Tengah", "Magelang"),
    ("magelang", "Jawa Tengah", "Magelang"),
    ("wonosobo", "Jawa Tengah", "Wonosobo"),
    ("purwodadi", "Jawa Tengah", "Grobogan"),
    ("majenang", "Jawa Tengah", "Cilacap"),
    ("cilacap", "Jawa Tengah", "Cilacap"),
    ("kebumen", "Jawa Tengah", "Kebumen"),
    ("tahunan", "Jawa Tengah", "Jepara"),
    ("jepara", "Jawa Tengah", "Jepara"),
    ("klaten", "Jawa Tengah", "Klaten"),
    ("ceper", "Jawa Tengah", "Klaten"),
    ("sragen", "Jawa Tengah", "Sragen"),
    ("tegal", "Jawa Tengah", "Tegal"),
    ("kudus", "Jawa Tengah", "Kudus"),
    ("demak", "Jawa Tengah", "Demak"),
    ("pati", "Jawa Tengah", "Pati"),
    ("kramat", "Jawa Tengah", "Tegal"),
    ("pekalongan", "Jawa Tengah", "Pekalongan"),
    ("pemalang", "Jawa Tengah", "Pemalang"),
    ("brebes", "Jawa Tengah", "Brebes"),
    ("purbalingga", "Jawa Tengah", "Purbalingga"),
    ("banjarnegara", "Jawa Tengah", "Banjarnegara"),
    ("wonogiri", "Jawa Tengah", "Wonogiri"),
    ("blora", "Jawa Tengah", "Blora"),
    ("mranggen", "Jawa Tengah", "Demak"),
    ("rembang", "Jawa Tengah", "Rembang"),

    # --- Bali ---
    ("denpasar", "Bali", "Denpasar"),
    ("abiansemal", "Bali", "Badung"),
    ("mengwi", "Bali", "Badung"),
    ("badung", "Bali", "Badung"),
    ("canggu", "Bali", "Badung"),
    ("kuta", "Bali", "Badung"),
    ("tegallalang", "Bali", "Gianyar"),
    ("blahbatuh", "Bali", "Gianyar"),
    ("sukawati", "Bali", "Gianyar"),
    ("gianyar", "Bali", "Gianyar"),
    ("ubud", "Bali", "Gianyar"),
    ("nusa penida", "Bali", "Klungkung"),
    ("klungkung", "Bali", "Klungkung"),
    ("karangasem", "Bali", "Karangasem"),
    ("singaraja", "Bali", "Buleleng"),
    ("buleleng", "Bali", "Buleleng"),
    ("tabanan", "Bali", "Tabanan"),
    ("jembrana", "Bali", "Jembrana"),
    ("bangli", "Bali", "Bangli"),

    # --- Sumatera ---
    ("percut sei tuan", "Sumatera Utara", "Deli Serdang"),
    ("tanjung morawa", "Sumatera Utara", "Deli Serdang"),
    ("deli serdang", "Sumatera Utara", "Deli Serdang"),
    ("pematangsiantar", "Sumatera Utara", "Pematangsiantar"),
    ("binjai", "Sumatera Utara", "Binjai"),
    ("medan", "Sumatera Utara", "Medan"),
    ("guguak panjang", "Sumatera Barat", "Bukittinggi"),
    ("bukittinggi", "Sumatera Barat", "Bukittinggi"),
    ("nanggalo", "Sumatera Barat", "Padang"),
    ("padang", "Sumatera Barat", "Padang"),
    ("marpoyan damai", "Riau", "Pekanbaru"),
    ("payung sekaki", "Riau", "Pekanbaru"),
    ("binawidya", "Riau", "Pekanbaru"),
    ("pekanbaru", "Riau", "Pekanbaru"),
    ("tuahmadani", "Riau", "Pekanbaru"),
    ("dumai", "Riau", "Dumai"),
    ("tanjung pinang", "Kepulauan Riau", "Tanjung Pinang"),
    ("tanjungpinang", "Kepulauan Riau", "Tanjung Pinang"),
    ("lubuk baja", "Kepulauan Riau", "Batam"),
    ("batu ampar", "Kepulauan Riau", "Batam"),
    ("bengkong", "Kepulauan Riau", "Batam"),
    ("batam", "Kepulauan Riau", "Batam"),
    ("bintan", "Kepulauan Riau", "Bintan"),
    ("alang-alang lebar", "Sumatera Selatan", "Palembang"),
    ("ilir barat", "Sumatera Selatan", "Palembang"),
    ("ilir timur", "Sumatera Selatan", "Palembang"),
    ("kemuning", "Sumatera Selatan", "Palembang"),
    ("palembang", "Sumatera Selatan", "Palembang"),
    ("bukitintan", "Bangka Belitung", "Pangkal Pinang"),
    ("pangkal pinang", "Bangka Belitung", "Pangkal Pinang"),
    ("pangkalpinang", "Bangka Belitung", "Pangkal Pinang"),
    ("bandar lampung", "Lampung", "Bandar Lampung"),
    ("tanjungkarang", "Lampung", "Bandar Lampung"),
    ("tanjung senang", "Lampung", "Bandar Lampung"),
    ("kedamaian", "Lampung", "Bandar Lampung"),
    ("way halim", "Lampung", "Bandar Lampung"),
    ("way kanan", "Lampung", "Way Kanan"),
    ("kota metro", "Lampung", "Metro"),
    ("sukarame", "Lampung", "Bandar Lampung"),
    ("kedaton", "Lampung", "Bandar Lampung"),
    ("enggal", "Lampung", "Bandar Lampung"),
    ("banda aceh", "Aceh", "Banda Aceh"),

    # --- Kalimantan ---
    ("kayong utara", "Kalimantan Barat", "Kayong Utara"),
    ("nanga pinoh", "Kalimantan Barat", "Melawi"),
    ("ketapang", "Kalimantan Barat", "Ketapang"),
    ("sungai raya", "Kalimantan Barat", "Kubu Raya"),
    ("pontianak", "Kalimantan Barat", "Pontianak"),
    ("singkawang", "Kalimantan Barat", "Singkawang"),
    ("kotawaringin", "Kalimantan Tengah", "Kotawaringin"),
    ("palangka raya", "Kalimantan Tengah", "Palangka Raya"),
    ("palangkaraya", "Kalimantan Tengah", "Palangka Raya"),
    ("landasan ulin", "Kalimantan Selatan", "Banjarbaru"),
    ("kota baru", "Kalimantan Selatan", "Kotabaru"),
    ("banjarmasin", "Kalimantan Selatan", "Banjarmasin"),
    ("banjarbaru", "Kalimantan Selatan", "Banjarbaru"),
    ("martapura", "Kalimantan Selatan", "Banjar"),
    ("sungai pinang", "Kalimantan Timur", "Samarinda"),
    ("balikpapan", "Kalimantan Timur", "Balikpapan"),
    ("samarinda", "Kalimantan Timur", "Samarinda"),
    ("loa janan", "Kalimantan Timur", "Kutai Kartanegara"),
    ("bontang", "Kalimantan Timur", "Bontang"),
    ("tarakan", "Kalimantan Utara", "Tarakan"),

    # --- Sulawesi ---
    ("biring kanaya", "Sulawesi Selatan", "Makassar"),
    ("panakkukang", "Sulawesi Selatan", "Makassar"),
    ("tamalanrea", "Sulawesi Selatan", "Makassar"),
    ("pallangga", "Sulawesi Selatan", "Gowa"),
    ("makassar", "Sulawesi Selatan", "Makassar"),
    ("parepare", "Sulawesi Selatan", "Parepare"),
    ("manado", "Sulawesi Utara", "Manado"),
    ("wenang", "Sulawesi Utara", "Manado"),
    ("bitung", "Sulawesi Utara", "Bitung"),
    ("kendari", "Sulawesi Tenggara", "Kendari"),
    ("palu", "Sulawesi Tengah", "Palu"),
    ("mamuju", "Sulawesi Barat", "Mamuju"),

    # --- Nusa Tenggara, Maluku, Papua ---
    ("mataram", "Nusa Tenggara Barat", "Mataram"),
    ("ampenan", "Nusa Tenggara Barat", "Mataram"),
    ("pemenang", "Nusa Tenggara Barat", "Lombok Utara"),
    ("lombok", "Nusa Tenggara Barat", "Lombok"),
    ("sumbawa", "Nusa Tenggara Barat", "Sumbawa"),
    ("pujut", "Nusa Tenggara Barat", "Lombok Tengah"),
    ("bima", "Nusa Tenggara Barat", "Bima"),
    ("kupang", "Nusa Tenggara Timur", "Kupang"),
    ("labuan bajo", "Nusa Tenggara Timur", "Manggarai Barat"),
    ("ambon", "Maluku", "Ambon"),
    ("ternate", "Maluku Utara", "Ternate"),
    ("jayapura", "Papua", "Jayapura"),
    ("manokwari", "Papua Barat", "Manokwari"),
    ("sorong", "Papua Barat Daya", "Sorong"),
    ("timika", "Papua Tengah", "Mimika"),
    ("merauke", "Papua Selatan", "Merauke"),
]

_REMOTE_OR_UNKNOWN_RE = re.compile(
    r"^\s*(?:indonesia|remote|wfh|work from home|anywhere|unknown|n/?a|null|none|-)\s*$",
    re.IGNORECASE,
)


def resolve_location(raw_location: object) -> Tuple[str, str, float, float]:
    """Resolve a single raw location string to ``(province, city_clean, lat, lon)``.

    Returns the fallback tuple for missing, remote, or unmapped locations.
    """
    if raw_location is None or pd.isna(raw_location):
        return (FALLBACK_LABEL, FALLBACK_LABEL, FALLBACK_COORDS[0], FALLBACK_COORDS[1])

    text = str(raw_location).strip()
    if not text or _REMOTE_OR_UNKNOWN_RE.match(text):
        return (FALLBACK_LABEL, FALLBACK_LABEL, FALLBACK_COORDS[0], FALLBACK_COORDS[1])

    lower = text.lower()

    # 1. Check specific city/district/regency keywords first so we get both province and city_clean
    for kw, province, city_clean in LOCATION_KEYWORDS:
        if kw in lower:
            lat, lon = PROVINCE_COORDS[province]
            return (province, city_clean, lat, lon)

    # 2. Fall back to explicit province names (longest match first)
    for alias, province in PROVINCE_ALIASES:
        if re.search(r"\b" + re.escape(alias) + r"\b", lower):
            lat, lon = PROVINCE_COORDS[province]
            # Extract city part if formatted as "City, Province"
            city_part = text.split(",")[0].strip() if "," in text else province
            return (province, city_part or province, lat, lon)

    return (FALLBACK_LABEL, FALLBACK_LABEL, FALLBACK_COORDS[0], FALLBACK_COORDS[1])


def enrich_locations(df: pd.DataFrame, location_col: str = "location") -> pd.DataFrame:
    """Return a copy of ``df`` enriched with ``province``, ``city_clean``, ``lat``, and ``lon``.

    Maps unique location values once for fast execution on large DataFrames.
    """
    if df is None or df.empty:
        out = pd.DataFrame() if df is None else df.copy()
        for col in ("province", "city_clean", "lat", "lon"):
            if col not in out.columns:
                out[col] = pd.Series(dtype="object" if col in ("province", "city_clean") else "float64")
        return out

    out = df.copy()
    if location_col not in out.columns:
        logger.warning("Column '%s' not found in DataFrame; applying fallback location.", location_col)
        out["province"] = FALLBACK_LABEL
        out["city_clean"] = FALLBACK_LABEL
        out["lat"] = FALLBACK_COORDS[0]
        out["lon"] = FALLBACK_COORDS[1]
        return out

    unique_locs = out[location_col].dropna().unique().tolist()
    lookup: Dict[object, Tuple[str, str, float, float]] = {
        loc: resolve_location(loc) for loc in unique_locs
    }
    fallback = (FALLBACK_LABEL, FALLBACK_LABEL, FALLBACK_COORDS[0], FALLBACK_COORDS[1])

    resolved = [lookup.get(loc, fallback) if pd.notna(loc) else fallback for loc in out[location_col]]
    out["province"] = [r[0] for r in resolved]
    out["city_clean"] = [r[1] for r in resolved]
    out["lat"] = [r[2] for r in resolved]
    out["lon"] = [r[3] for r in resolved]
    return out


def aggregate_geo_summary(
    df: pd.DataFrame,
    include_unknown: bool = False,
) -> pd.DataFrame:
    """Aggregate enriched job postings by ``(province, lat, lon)``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with job postings (enriched automatically if ``province`` is missing).
    include_unknown : bool, default False
        Whether to include the ``Indonesia / Remote / Unknown`` fallback bucket.

    Returns
    -------
    pd.DataFrame
        Columns: ``province``, ``lat``, ``lon``, ``total_jobs``, ``top_category``,
        ``accuracy_pct``, ``avg_salary_max``.
    """
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["province", "lat", "lon", "total_jobs", "top_category", "accuracy_pct", "avg_salary_max"]
        )

    work = df if {"province", "lat", "lon"}.issubset(df.columns) else enrich_locations(df)
    if not include_unknown:
        work = work[work["province"] != FALLBACK_LABEL]

    if work.empty:
        return pd.DataFrame(
            columns=["province", "lat", "lon", "total_jobs", "top_category", "accuracy_pct", "avg_salary_max"]
        )

    cat_col = "predicted_category" if "predicted_category" in work.columns else "category_label"

    def _top_category(series: pd.Series) -> str:
        modes = series.dropna().mode()
        return str(modes.iloc[0]) if not modes.empty else "Unknown"

    agg_spec: Dict[str, Tuple[str, object]] = {
        "total_jobs": ("province", "size"),
    }
    if cat_col in work.columns:
        agg_spec["top_category"] = (cat_col, _top_category)
    if "is_correct" in work.columns:
        agg_spec["accuracy_pct"] = ("is_correct", lambda s: round(float(s.astype(float).mean()) * 100.0, 2))
    if "salary_max" in work.columns:
        agg_spec["avg_salary_max"] = ("salary_max", lambda s: round(float(s.dropna().mean()), 0) if s.notna().any() else 0.0)

    summary = (
        work.groupby(["province", "lat", "lon"], as_index=False)
        .agg(**agg_spec)
        .sort_values("total_jobs", ascending=False)
        .reset_index(drop=True)
    )

    for col, default in (("top_category", "N/A"), ("accuracy_pct", 0.0), ("avg_salary_max", 0.0)):
        if col not in summary.columns:
            summary[col] = default

    return summary[["province", "lat", "lon", "total_jobs", "top_category", "accuracy_pct", "avg_salary_max"]]
