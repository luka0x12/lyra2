#!/usr/bin/env python3
"""Build the curated 20k Serbian instruction-tuning corpus for Lyra-2 SPAN Instruct.

Everything is generated deterministically from verifiable tables and templates:
no network, no machine translation, no raw web dump. Serbian is written in Latin
script with proper diacritics (č, ć, đ, š, ž) to match the pretraining corpus.

Output rows: question, answer, source, language, category, subcategory.
"""

import argparse
import json
import os
import random
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "data" / "SFT" / "serbian_core.jsonl"
TARGET_ROWS = 20000

CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
CHAT_RE = re.compile(r"<\|[^|]{1,32}\|>|<<SYS>>|\[INST\]|\[/INST\]")
URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def norm_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def sentence(text):
    text = " ".join(text.split()).strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


class Collector:
    def __init__(self, target=TARGET_ROWS):
        self.target = target
        self.rows = []
        self.seen = set()
        self.counts = Counter()
        self.subcounts = Counter()

    def add(self, category, question, answer, subcategory=None):
        if len(self.rows) >= self.target:
            return False
        question = " ".join(str(question).split()).strip()
        answer = " ".join(str(answer).split()).strip()
        if not question or not answer:
            return False
        if len(question) > 500 or len(answer) > 1400:
            return False
        text = question + "\n" + answer
        if CYRILLIC_RE.search(text) or CHAT_RE.search(text) or URL_RE.search(text):
            return False
        if CTRL_RE.search(text) or "\ufffd" in text:
            return False
        key = norm_key(question)
        if not key or key in self.seen:
            return False
        self.seen.add(key)
        row = {
            "question": question,
            "answer": answer,
            "source": "serbian_core",
            "language": "sr",
            "category": category,
        }
        if subcategory:
            row["subcategory"] = subcategory
            self.subcounts[(category, subcategory)] += 1
        self.rows.append(row)
        self.counts[category] += 1
        return True

    def fill(self, category, quota, pairs, subcategory=None):
        added = 0
        for item in pairs:
            if added >= quota:
                break
            if isinstance(item, tuple) and len(item) == 3:
                q, a, sub = item
            else:
                q, a = item
                sub = subcategory
            if self.add(category, q, a, sub):
                added += 1
        return added

# Structured factual tables

# (nominative, genitive, capital, continent, continent_locative, plural?)
COUNTRIES = [
    ("Srbija", "Srbije", "Beograd", "Evropa", "u Evropi", False),
    ("Hrvatska", "Hrvatske", "Zagreb", "Evropa", "u Evropi", False),
    ("Bosna i Hercegovina", "Bosne i Hercegovine", "Sarajevo", "Evropa", "u Evropi", False),
    ("Crna Gora", "Crne Gore", "Podgorica", "Evropa", "u Evropi", False),
    ("Severna Makedonija", "Severne Makedonije", "Skoplje", "Evropa", "u Evropi", False),
    ("Slovenija", "Slovenije", "Ljubljana", "Evropa", "u Evropi", False),
    ("Albanija", "Albanije", "Tirana", "Evropa", "u Evropi", False),
    ("Grčka", "Grčke", "Atina", "Evropa", "u Evropi", False),
    ("Bugarska", "Bugarske", "Sofija", "Evropa", "u Evropi", False),
    ("Rumunija", "Rumunije", "Bukurešt", "Evropa", "u Evropi", False),
    ("Mađarska", "Mađarske", "Budimpešta", "Evropa", "u Evropi", False),
    ("Austrija", "Austrije", "Beč", "Evropa", "u Evropi", False),
    ("Nemačka", "Nemačke", "Berlin", "Evropa", "u Evropi", False),
    ("Francuska", "Francuske", "Pariz", "Evropa", "u Evropi", False),
    ("Italija", "Italije", "Rim", "Evropa", "u Evropi", False),
    ("Španija", "Španije", "Madrid", "Evropa", "u Evropi", False),
    ("Portugal", "Portugala", "Lisabon", "Evropa", "u Evropi", False),
    ("Ujedinjeno Kraljevstvo", "Ujedinjenog Kraljevstva", "London", "Evropa", "u Evropi", False),
    ("Irska", "Irske", "Dablin", "Evropa", "u Evropi", False),
    ("Holandija", "Holandije", "Amsterdam", "Evropa", "u Evropi", False),
    ("Belgija", "Belgije", "Brisel", "Evropa", "u Evropi", False),
    ("Švajcarska", "Švajcarske", "Bern", "Evropa", "u Evropi", False),
    ("Lihtenštajn", "Lihtenštajna", "Vaduz", "Evropa", "u Evropi", False),
    ("Češka", "Češke", "Prag", "Evropa", "u Evropi", False),
    ("Slovačka", "Slovačke", "Bratislava", "Evropa", "u Evropi", False),
    ("Poljska", "Poljske", "Varšava", "Evropa", "u Evropi", False),
    ("Danska", "Danske", "Kopenhagen", "Evropa", "u Evropi", False),
    ("Norveška", "Norveške", "Oslo", "Evropa", "u Evropi", False),
    ("Švedska", "Švedske", "Stokholm", "Evropa", "u Evropi", False),
    ("Finska", "Finske", "Helsinki", "Evropa", "u Evropi", False),
    ("Island", "Islanda", "Rejkjavik", "Evropa", "u Evropi", False),
    ("Estonija", "Estonije", "Talin", "Evropa", "u Evropi", False),
    ("Letonija", "Letonije", "Riga", "Evropa", "u Evropi", False),
    ("Litvanija", "Litvanije", "Vilnjus", "Evropa", "u Evropi", False),
    ("Belorusija", "Belorusije", "Minsk", "Evropa", "u Evropi", False),
    ("Ukrajina", "Ukrajine", "Kijev", "Evropa", "u Evropi", False),
    ("Rusija", "Rusije", "Moskva", "Evropa i Azija", "u Evropi i Aziji", False),
    ("Moldavija", "Moldavije", "Kišinjev", "Evropa", "u Evropi", False),
    ("Malta", "Malte", "Valeta", "Evropa", "u Evropi", False),
    ("Andora", "Andore", "Andora la Velja", "Evropa", "u Evropi", False),
    ("Turska", "Turske", "Ankara", "Evropa i Azija", "u Evropi i Aziji", False),
    ("Gruzija", "Gruzije", "Tbilisi", "Evropa i Azija", "u Evropi i Aziji", False),
    ("Jermenija", "Jermenije", "Jerevan", "Azija", "u Aziji", False),
    ("Azerbejdžan", "Azerbejdžana", "Baku", "Azija", "u Aziji", False),
    ("Kina", "Kine", "Peking", "Azija", "u Aziji", False),
    ("Japan", "Japana", "Tokio", "Azija", "u Aziji", False),
    ("Južna Koreja", "Južne Koreje", "Seul", "Azija", "u Aziji", False),
    ("Severna Koreja", "Severne Koreje", "Pjongjang", "Azija", "u Aziji", False),
    ("Indija", "Indije", "Nju Delhi", "Azija", "u Aziji", False),
    ("Pakistan", "Pakistana", "Islamabad", "Azija", "u Aziji", False),
    ("Bangladeš", "Bangladeša", "Daka", "Azija", "u Aziji", False),
    ("Šri Lanka", "Šri Lanke", "Kolombo", "Azija", "u Aziji", False),
    ("Nepal", "Nepala", "Katmandu", "Azija", "u Aziji", False),
    ("Butan", "Butana", "Timpu", "Azija", "u Aziji", False),
    ("Tajland", "Tajlanda", "Bangkok", "Azija", "u Aziji", False),
    ("Vijetnam", "Vijetnama", "Hanoj", "Azija", "u Aziji", False),
    ("Kambodža", "Kambodže", "Pnom Pen", "Azija", "u Aziji", False),
    ("Laos", "Laosa", "Vijentijan", "Azija", "u Aziji", False),
    ("Mjanmar", "Mjanmara", "Nejpjido", "Azija", "u Aziji", False),
    ("Malezija", "Malezije", "Kuala Lumpur", "Azija", "u Aziji", False),
    ("Indonezija", "Indonezije", "Džakarta", "Azija", "u Aziji", False),
    ("Filipini", "Filipina", "Manila", "Azija", "u Aziji", True),
    ("Brunej", "Bruneja", "Bandar Seri Begavan", "Azija", "u Aziji", False),
    ("Istočni Timor", "Istočnog Timora", "Dili", "Azija", "u Aziji", False),
    ("Mongolija", "Mongolije", "Ulan Bator", "Azija", "u Aziji", False),
    ("Kazahstan", "Kazahstana", "Astana", "Azija", "u Aziji", False),
    ("Uzbekistan", "Uzbekistana", "Taškent", "Azija", "u Aziji", False),
    ("Turkmenistan", "Turkmenistana", "Ašhabad", "Azija", "u Aziji", False),
    ("Kirgistan", "Kirgistana", "Biškek", "Azija", "u Aziji", False),
    ("Tadžikistan", "Tadžikistana", "Dušanbe", "Azija", "u Aziji", False),
    ("Iran", "Irana", "Teheran", "Azija", "u Aziji", False),
    ("Irak", "Iraka", "Bagdad", "Azija", "u Aziji", False),
    ("Saudijska Arabija", "Saudijske Arabije", "Rijad", "Azija", "u Aziji", False),
    ("Ujedinjeni Arapski Emirati", "Ujedinjenih Arapskih Emirata", "Abu Dabi", "Azija", "u Aziji", True),
    ("Katar", "Katara", "Doha", "Azija", "u Aziji", False),
    ("Oman", "Omana", "Maskat", "Azija", "u Aziji", False),
    ("Jemen", "Jemena", "Sana", "Azija", "u Aziji", False),
    ("Jordan", "Jordana", "Aman", "Azija", "u Aziji", False),
    ("Liban", "Libana", "Bejrut", "Azija", "u Aziji", False),
    ("Sirija", "Sirije", "Damask", "Azija", "u Aziji", False),
    ("Egipat", "Egipta", "Kairo", "Afrika", "u Africi", False),
    ("Libija", "Libije", "Tripoli", "Afrika", "u Africi", False),
    ("Maroko", "Maroka", "Rabat", "Afrika", "u Africi", False),
    ("Sudan", "Sudana", "Hartum", "Afrika", "u Africi", False),
    ("Južni Sudan", "Južnog Sudana", "Džuba", "Afrika", "u Africi", False),
    ("Etiopija", "Etiopije", "Adis Abeba", "Afrika", "u Africi", False),
    ("Eritreja", "Eritreje", "Asmara", "Afrika", "u Africi", False),
    ("Somalija", "Somalije", "Mogadiš", "Afrika", "u Africi", False),
    ("Kenija", "Kenije", "Najrobi", "Afrika", "u Africi", False),
    ("Uganda", "Ugande", "Kampala", "Afrika", "u Africi", False),
    ("Ruanda", "Ruande", "Kigali", "Afrika", "u Africi", False),
    ("Burundi", "Burundija", "Gitega", "Afrika", "u Africi", False),
    ("Tanzanija", "Tanzanije", "Dodoma", "Afrika", "u Africi", False),
    ("Malavi", "Malavija", "Lilongve", "Afrika", "u Africi", False),
    ("Zambija", "Zambije", "Lusaka", "Afrika", "u Africi", False),
    ("Zimbabve", "Zimbabvea", "Harare", "Afrika", "u Africi", False),
    ("Mozambik", "Mozambika", "Maputo", "Afrika", "u Africi", False),
    ("Bocvana", "Bocvane", "Gaborone", "Afrika", "u Africi", False),
    ("Namibija", "Namibije", "Vindhuk", "Afrika", "u Africi", False),
    ("Južna Afrika", "Južne Afrike", "Pretorija", "Afrika", "u Africi", False),
    ("Lesoto", "Lesota", "Maseru", "Afrika", "u Africi", False),
    ("Esvatini", "Esvatinija", "Mbabane", "Afrika", "u Africi", False),
    ("Madagaskar", "Madagaskara", "Antananarivo", "Afrika", "u Africi", False),
    ("Mauricijus", "Mauricijusa", "Port Luis", "Afrika", "u Africi", False),
    ("Sejšeli", "Sejšela", "Viktorija", "Afrika", "u Africi", True),
    ("Komori", "Komora", "Moroni", "Afrika", "u Africi", True),
    ("Nigerija", "Nigerije", "Abuja", "Afrika", "u Africi", False),
    ("Niger", "Nigera", "Nijamej", "Afrika", "u Africi", False),
    ("Čad", "Čada", "Ndžamena", "Afrika", "u Africi", False),
    ("Kamerun", "Kameruna", "Jaunde", "Afrika", "u Africi", False),
    ("Centralnoafrička Republika", "Centralnoafričke Republike", "Bangi", "Afrika", "u Africi", False),
    ("Gabon", "Gabona", "Librevil", "Afrika", "u Africi", False),
    ("Republika Kongo", "Republike Kongo", "Brazavil", "Afrika", "u Africi", False),
    ("Demokratska Republika Kongo", "Demokratske Republike Kongo", "Kinšasa", "Afrika", "u Africi", False),
    ("Angola", "Angole", "Luanda", "Afrika", "u Africi", False),
    ("Gana", "Gane", "Akra", "Afrika", "u Africi", False),
    ("Obala Slonovače", "Obale Slonovače", "Jamusukro", "Afrika", "u Africi", False),
    ("Liberija", "Liberije", "Monrovija", "Afrika", "u Africi", False),
    ("Sijera Leone", "Sijera Leonea", "Fritaun", "Afrika", "u Africi", False),
    ("Gvineja", "Gvineje", "Konakri", "Afrika", "u Africi", False),
    ("Gvineja Bisao", "Gvineje Bisao", "Bisao", "Afrika", "u Africi", False),
    ("Senegal", "Senegala", "Dakar", "Afrika", "u Africi", False),
    ("Gambija", "Gambije", "Banjul", "Afrika", "u Africi", False),
    ("Mali", "Malija", "Bamako", "Afrika", "u Africi", False),
    ("Burkina Faso", "Burkine Faso", "Uagadugu", "Afrika", "u Africi", False),
    ("Togo", "Togoa", "Lome", "Afrika", "u Africi", False),
    ("Benin", "Benina", "Porto Novo", "Afrika", "u Africi", False),
    ("Mauritanija", "Mauritanije", "Nuakšot", "Afrika", "u Africi", False),
    ("Kabo Verde", "Kabo Verdea", "Praja", "Afrika", "u Africi", False),
    ("Sjedinjene Američke Države", "Sjedinjenih Američkih Država", "Vašington", "Severna Amerika", "u Severnoj Americi", True),
    ("Kanada", "Kanade", "Otava", "Severna Amerika", "u Severnoj Americi", False),
    ("Meksiko", "Meksika", "Meksiko Siti", "Severna Amerika", "u Severnoj Americi", False),
    ("Belize", "Beliza", "Belmopan", "Severna Amerika", "u Severnoj Americi", False),
    ("Honduras", "Hondurasa", "Tegusigalpa", "Severna Amerika", "u Severnoj Americi", False),
    ("Salvador", "Salvadora", "San Salvador", "Severna Amerika", "u Severnoj Americi", False),
    ("Nikaragva", "Nikaragve", "Managva", "Severna Amerika", "u Severnoj Americi", False),
    ("Kostarika", "Kostarike", "San Hoze", "Severna Amerika", "u Severnoj Americi", False),
    ("Kuba", "Kube", "Havana", "Severna Amerika", "u Severnoj Americi", False),
    ("Jamajka", "Jamajke", "Kingston", "Severna Amerika", "u Severnoj Americi", False),
    ("Haiti", "Haitija", "Port o Prens", "Severna Amerika", "u Severnoj Americi", False),
    ("Dominikanska Republika", "Dominikanske Republike", "Santo Domingo", "Severna Amerika", "u Severnoj Americi", False),
    ("Bahami", "Bahama", "Nasau", "Severna Amerika", "u Severnoj Americi", True),
    ("Brazil", "Brazila", "Brazilija", "Južna Amerika", "u Južnoj Americi", False),
    ("Argentina", "Argentine", "Buenos Ajres", "Južna Amerika", "u Južnoj Americi", False),
    ("Čile", "Čilea", "Santjago", "Južna Amerika", "u Južnoj Americi", False),
    ("Peru", "Perua", "Lima", "Južna Amerika", "u Južnoj Americi", False),
    ("Kolumbija", "Kolumbije", "Bogota", "Južna Amerika", "u Južnoj Americi", False),
    ("Venecuela", "Venecuele", "Karakas", "Južna Amerika", "u Južnoj Americi", False),
    ("Ekvador", "Ekvadora", "Kito", "Južna Amerika", "u Južnoj Americi", False),
    ("Paragvaj", "Paragvaja", "Asunsion", "Južna Amerika", "u Južnoj Americi", False),
    ("Urugvaj", "Urugvaja", "Montevideo", "Južna Amerika", "u Južnoj Americi", False),
    ("Gvajana", "Gvajane", "Džordžtaun", "Južna Amerika", "u Južnoj Americi", False),
    ("Surinam", "Surinama", "Paramaribo", "Južna Amerika", "u Južnoj Americi", False),
    ("Australija", "Australije", "Kanbera", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Novi Zeland", "Novog Zelanda", "Velington", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Papua Nova Gvineja", "Papue Nove Gvineje", "Port Moresbi", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Fidži", "Fidžija", "Suva", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Samoa", "Samoe", "Apija", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Tonga", "Tonge", "Nukualofa", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Vanuatu", "Vanuatua", "Port Vila", "Australija i Okeanija", "u Australiji i Okeaniji", False),
    ("Solomonska Ostrva", "Solomonskih Ostrva", "Honiara", "Australija i Okeanija", "u Australiji i Okeaniji", True),
]


PLANETS = [
    ("Merkur", 1, "najmanja planeta i najbliža Suncu", "nema satelita"),
    ("Venera", 2, "najtoplija planeta", "najbliža je Zemlji po veličini"),
    ("Zemlja", 3, "naša planeta", "ima jedan prirodni satelit, Mesec"),
    ("Mars", 4, "crvena planeta", "ima dva satelita, Fobos i Deimos"),
    ("Jupiter", 5, "najveća planeta u Sunčevom sistemu", "ima Veliku crvenu pegu"),
    ("Saturn", 6, "druga najveća planeta", "poznat je po prstenovima"),
    ("Uran", 7, "ledeni džin", "rotira skoro na strani"),
    ("Neptun", 8, "najudaljenija planeta od Sunca", "ima najjače vetrove u Sunčevom sistemu"),
]


ELEMENTS = [
    ("Vodonik", "H", 1), ("Helijum", "He", 2), ("Litijum", "Li", 3),
    ("Berilijum", "Be", 4), ("Bor", "B", 5), ("Ugljenik", "C", 6),
    ("Azot", "N", 7), ("Kiseonik", "O", 8), ("Fluor", "F", 9),
    ("Neon", "Ne", 10), ("Natrijum", "Na", 11), ("Magnezijum", "Mg", 12),
    ("Aluminijum", "Al", 13), ("Silicijum", "Si", 14), ("Fosfor", "P", 15),
    ("Sumpor", "S", 16), ("Hlor", "Cl", 17), ("Argon", "Ar", 18),
    ("Kalijum", "K", 19), ("Kalcijum", "Ca", 20), ("Hrom", "Cr", 24),
    ("Mangan", "Mn", 25), ("Gvožđe", "Fe", 26), ("Bakar", "Cu", 29),
    ("Cink", "Zn", 30), ("Srebro", "Ag", 47), ("Zlato", "Au", 79),
    ("Živa", "Hg", 80), ("Olovo", "Pb", 82), ("Uran", "U", 92),
]


# (animal, class, diet, habitat)
ANIMALS = [
    ("lav", "sisar", "mesožder", "afričke savane"),
    ("tigar", "sisar", "mesožder", "šume Azije"),
    ("slon", "sisar", "biljojed", "Afrika i Azija"),
    ("žirafa", "sisar", "biljojed", "afričke savane"),
    ("zebra", "sisar", "biljojed", "afričke savane"),
    ("gepard", "sisar", "mesožder", "afričke savane"),
    ("vuk", "sisar", "mesožder", "šume i planine"),
    ("lisica", "sisar", "svaštojed", "šume i livade"),
    ("medved", "sisar", "svaštojed", "šume"),
    ("jelen", "sisar", "biljojed", "šume"),
    ("zec", "sisar", "biljojed", "livade i šume"),
    ("jež", "sisar", "svaštojed", "šume i livade"),
    ("slepi miš", "sisar", "svaštojed", "pećine i šume"),
    ("kit", "sisar", "mesožder", "okeani"),
    ("delfin", "sisar", "mesožder", "mora i okeani"),
    ("gorila", "sisar", "biljojed", "afričke šume"),
    ("šimpanza", "sisar", "svaštojed", "afričke šume"),
    ("kamila", "sisar", "biljojed", "pustinje"),
    ("pas", "sisar", "svaštojed", "domaće životinje"),
    ("mačka", "sisar", "mesožder", "domaće životinje"),
    ("konj", "sisar", "biljojed", "livade i farme"),
    ("krava", "sisar", "biljojed", "farme"),
    ("ovca", "sisar", "biljojed", "pašnjaci"),
    ("koza", "sisar", "biljojed", "brdski pašnjaci"),
    ("svinja", "sisar", "svaštojed", "farme"),
    ("orao", "ptica", "mesožder", "planine"),
    ("soko", "ptica", "mesožder", "planine i livade"),
    ("sova", "ptica", "mesožder", "šume"),
    ("golub", "ptica", "biljojed", "gradovi i sela"),
    ("vrabac", "ptica", "svaštojed", "gradovi i sela"),
    ("lasta", "ptica", "mesožder", "sela i gradovi"),
    ("pingvin", "ptica", "mesožder", "Antarktik i hladna mora"),
    ("noj", "ptica", "svaštojed", "afričke savane"),
    ("patka", "ptica", "svaštojed", "reke i jezera"),
    ("žaba", "vodozemac", "mesožder", "vlažna mesta i bare"),
    ("zmija", "gmizavac", "mesožder", "šume i livade"),
    ("kornjača", "gmizavac", "svaštojed", "kopno i voda"),
    ("krokodil", "gmizavac", "mesožder", "reke i močvare"),
    ("ajkula", "riba", "mesožder", "mora i okeani"),
    ("pčela", "insekt", "biljojed", "košnice i cvetne livade"),
]


DAYS = ["ponedeljak", "utorak", "sreda", "četvrtak", "petak", "subota", "nedelja"]
MONTHS = [
    ("januar", 31, "zima"), ("februar", 28, "zima"), ("mart", 31, "proleće"),
    ("april", 30, "proleće"), ("maj", 31, "proleće"), ("jun", 30, "leto"),
    ("jul", 31, "leto"), ("avgust", 31, "leto"), ("septembar", 30, "jesen"),
    ("oktobar", 31, "jesen"), ("novembar", 30, "jesen"), ("decembar", 31, "zima"),
]


SPELLING_WORDS = [
    "škola", "učenik", "učenica", "učitelj", "učiteljica", "knjiga", "sveska",
    "olovka", "tabla", "kreda", "zadatak", "domaći", "odgovor", "pitanje",
    "reč", "rečenica", "slovo", "jezik", "pismo", "čitanje", "pisanje",
    "računanje", "matematika", "istorija", "geografija", "biologija", "hemija",
    "fizika", "muzika", "odmor", "raspust", "torba", "pernica", "lenjir",
    "gumica", "makaze", "lepak", "bojice", "papir", "udžbenik", "lektira",
    "pesma", "priča", "roman", "basna", "pozorište", "bioskop", "glumac",
    "glumica", "reditelj", "publika", "karta", "predstava", "izložba", "muzej",
    "galerija", "biblioteka", "čitaonica", "čitalac", "pisac", "pesnik",
    "pesnikinja", "književnik", "pripovetka", "drama", "komedija", "tragedija",
    "strofa", "rima", "metafora", "poređenje", "junak", "junakinja", "radnja",
    "tema", "ideja", "poruka", "zaključak", "uvod", "razrada", "naslov",
    "autor", "izdavač", "štampa", "stranica", "poglavlje", "sadržaj", "rečnik",
    "pravopis", "gramatika", "akcenat", "slog", "samoglasnik", "suglasnik",
    "glagol", "imenica", "pridev", "zamenica", "padež", "azbuka", "ćirilica",
    "latinica", "dijakritik", "kuća", "bašta", "šuma", "livada", "polje",
    "reka", "jezero", "more", "planina", "dolina", "brdo", "stena", "kamen",
    "pesak", "zemlja", "voda", "vazduh", "vatra", "sunce", "mesec", "zvezda",
    "nebo", "oblak", "kiša", "sneg", "vetar", "oluja", "munja", "grom", "duga",
    "mraz", "led", "rosa", "magla", "jutro", "veče", "noć", "nedelja", "godina",
    "vreme", "sat", "minut", "sekunda", "proleće", "leto", "jesen", "zima",
    "cvet", "trava", "drvo", "list", "grana", "koren", "plod", "seme",
    "jabuka", "kruška", "šljiva", "trešnja", "jagoda", "malina", "kupina",
    "borovnica", "grožđe", "lubenica", "dinja", "narandža", "limun", "krompir",
    "šargarepa", "kupus", "karfiol", "brokoli", "paradajz", "paprika",
    "krastavac", "tikvica", "pasulj", "grašak", "sočivo", "pirinač", "pšenica",
    "kukuruz", "hleb", "kolač", "torta", "keks", "sladoled", "čokolada", "med",
    "šećer", "so", "biber", "ulje", "sirće", "mleko", "sir", "kajmak", "jaje",
    "meso", "riba", "piletina", "jagnjetina", "svinjetina", "supa", "čorba",
    "sos", "salata", "sendvič", "palačinka", "pita", "burek", "ajvar", "pekmez",
    "džem", "sok", "čaj", "kafa", "limunada", "vino", "rakija", "pivo",
    "pas", "mačka", "konj", "krava", "ovca", "koza", "svinja", "kokoška",
    "petao", "patka", "guska", "ćurka", "golub", "vrabac", "lasta", "sova",
    "orao", "soko", "jastreb", "gavran", "svraka", "detlić", "pelikan",
    "pingvin", "noj", "labud", "roda", "žaba", "zmija", "gušter", "kornjača",
    "krokodil", "ajkula", "kit", "delfin", "hobotnica", "pauk", "mrav", "pčela",
    "leptir", "bubamara", "muva", "komarac", "puž", "jež", "miš", "pacov",
    "zec", "veverica", "lisica", "vuk", "medved", "lav", "tigar", "leopard",
    "gepard", "slon", "žirafa", "zebra", "majmun", "gorila", "šimpanza",
    "nosorog", "kamila", "jelen", "srna", "ris", "vidra", "dabar", "lasica",
    "glava", "kosa", "čelo", "obrva", "oko", "trepavica", "nos", "uvo", "usta",
    "usna", "zub", "jezik", "grlo", "vrat", "rame", "ruka", "lakat", "šaka",
    "prst", "nokat", "leđa", "stomak", "struk", "kuk", "noga", "koleno",
    "gležanj", "stopalo", "koža", "kost", "mišić", "zglob", "tetiva", "krv",
    "srce", "pluća", "jetra", "bubreg", "želudac", "crevo", "mozak", "nerv",
    "žila", "veliki", "mali", "visok", "nizak", "dug", "kratak", "širok",
    "uzak", "debeo", "tanak", "težak", "lak", "brz", "spor", "topao", "hladan",
    "vruć", "leden", "svetao", "taman", "lep", "ružan", "dobar", "loš",
    "pametan", "jak", "slab", "zdrav", "bolestan", "srećan", "tužan", "veseo",
    "ozbiljan", "miran", "nemiran", "tih", "glasan", "čist", "prljav", "pun",
    "prazan", "bogat", "siromašan", "mlad", "star", "nov", "svež", "pokvaren",
    "zreo", "zelen", "crven", "plav", "žut", "crn", "beo", "siv", "braon",
    "roze", "narandžast", "ljubičast", "raditi", "učiti", "čitati", "pisati",
    "govoriti", "slušati", "gledati", "videti", "čuti", "osetiti", "misliti",
    "znati", "razumeti", "pamtiti", "zaboraviti", "voleti", "želeti", "moći",
    "morati", "hteti", "ići", "doći", "otići", "stići", "krenuti", "stati",
    "sedeti", "ležati", "stajati", "trčati", "hodati", "skakati", "plivati",
    "leteti", "voziti", "putovati", "kupiti", "prodati", "platiti", "dati",
    "uzeti", "doneti", "odneti", "poslati", "primiti", "otvoriti", "zatvoriti",
    "početi", "završiti", "nastaviti", "prekinuti", "pomoći", "pitati",
    "odgovoriti", "reći", "pokazati", "objasniti", "ponoviti", "proveriti",
    "izračunati", "uporediti", "izabrati", "odlučiti", "probati", "uspeti",
    "pogrešiti", "ispraviti", "naučiti", "podučiti", "igrati", "pevati",
    "plesati", "crtati", "slikati", "kuvati", "prati", "čistiti", "popraviti",
    "pokvariti", "otkriti", "pronaći", "izgubiti", "naći", "čekati", "žuriti",
    "odmoriti", "spavati", "obući", "skinuti", "oprati", "obrisati",
]

# Remove duplicates while preserving order.
SPELLING_WORDS = list(dict.fromkeys(SPELLING_WORDS))

TRANSLATIONS = [
    # greetings and polite phrases
    ("hello", "zdravo"), ("hi", "ćao"), ("good morning", "dobro jutro"),
    ("good afternoon", "dobar dan"), ("good evening", "dobro veče"),
    ("good night", "laku noć"), ("goodbye", "doviđenja"),
    ("see you", "vidimo se"), ("see you later", "vidimo se kasnije"),
    ("see you tomorrow", "vidimo se sutra"), ("how are you?", "kako si?"),
    ("how is it going?", "kako ide?"), ("what's up?", "šta ima?"),
    ("i'm fine", "dobro sam"), ("thank you", "hvala"),
    ("thank you very much", "hvala puno"), ("you're welcome", "nema na čemu"),
    ("please", "molim"), ("excuse me", "izvinite"), ("sorry", "žao mi je"),
    ("yes", "da"), ("no", "ne"), ("maybe", "možda"),
    ("of course", "naravno"), ("no problem", "nema problema"),
    ("i agree", "slažem se"), ("i don't understand", "ne razumem"),
    ("i don't know", "ne znam"), ("what is your name?", "kako se zoveš?"),
    ("my name is Ana", "zovem se Ana"), ("nice to meet you", "drago mi je"),
    ("where are you from?", "odakle si?"), ("i am from Serbia", "ja sam iz Srbije"),
    ("how old are you?", "koliko imaš godina?"),
    ("i am twenty years old", "imam dvadeset godina"),
    ("welcome", "dobrodošli"), ("good luck", "srećno"),
    ("happy birthday", "srećan rođendan"), ("happy new year", "srećna Nova godina"),
    ("merry christmas", "srećan Božić"), ("congratulations", "čestitam"),
    ("have a nice day", "prijatan dan"), ("have a nice trip", "srećan put"),
    ("get well soon", "brzo ozdravi"), ("all the best", "sve najbolje"),
    ("cheers", "živeli"), ("enjoy your meal", "prijatno"),
    # numbers
    ("zero", "nula"), ("one", "jedan"), ("two", "dva"), ("three", "tri"),
    ("four", "četiri"), ("five", "pet"), ("six", "šest"), ("seven", "sedam"),
    ("eight", "osam"), ("nine", "devet"), ("ten", "deset"),
    ("eleven", "jedanaest"), ("twelve", "dvanaest"), ("thirteen", "trinaest"),
    ("fourteen", "četrnaest"), ("fifteen", "petnaest"), ("sixteen", "šesnaest"),
    ("seventeen", "sedamnaest"), ("eighteen", "osamnaest"),
    ("nineteen", "devetnaest"), ("twenty", "dvadeset"), ("thirty", "trideset"),
    ("forty", "četrdeset"), ("fifty", "pedeset"), ("hundred", "sto"),
    ("thousand", "hiljada"),
    # days, months, seasons
    ("Monday", "ponedeljak"), ("Tuesday", "utorak"), ("Wednesday", "sreda"),
    ("Thursday", "četvrtak"), ("Friday", "petak"), ("Saturday", "subota"),
    ("Sunday", "nedelja"), ("January", "januar"), ("February", "februar"),
    ("March", "mart"), ("April", "april"), ("May", "maj"), ("June", "jun"),
    ("July", "jul"), ("August", "avgust"), ("September", "septembar"),
    ("October", "oktobar"), ("November", "novembar"), ("December", "decembar"),
    ("spring", "proleće"), ("summer", "leto"), ("autumn", "jesen"),
    ("winter", "zima"),
    # family and people
    ("mother", "majka"), ("father", "otac"), ("brother", "brat"),
    ("sister", "sestra"), ("son", "sin"), ("daughter", "ćerka"),
    ("grandmother", "baka"), ("grandfather", "deda"), ("child", "dete"),
    ("baby", "beba"), ("friend", "prijatelj"), ("neighbor", "komšija"),
    ("teacher", "učitelj"), ("student", "student"), ("pupil", "učenik"), ("doctor", "lekar"),
    ("man", "čovek"), ("woman", "žena"), ("boy", "dečak"),
    ("girl", "devojčica"),
    # food and drink
    ("water", "voda"), ("bread", "hleb"), ("milk", "mleko"),
    ("coffee", "kafa"), ("tea", "čaj"), ("apple", "jabuka"),
    ("pear", "kruška"), ("plum", "šljiva"), ("cherry", "trešnja"),
    ("strawberry", "jagoda"), ("raspberry", "malina"), ("blackberry", "kupina"),
    ("grape", "grožđe"), ("watermelon", "lubenica"), ("orange", "narandža"),
    ("lemon", "limun"), ("potato", "krompir"), ("carrot", "šargarepa"),
    ("onion", "luk"), ("cabbage", "kupus"), ("tomato", "paradajz"),
    ("pepper", "paprika"), ("cucumber", "krastavac"), ("bean", "pasulj"),
    ("rice", "pirinač"), ("wheat", "pšenica"), ("corn", "kukuruz"),
    ("cheese", "sir"), ("egg", "jaje"), ("meat", "meso"),
    ("fish", "riba"), ("chicken", "piletina"), ("soup", "supa"),
    ("salad", "salata"), ("sandwich", "sendvič"), ("pancake", "palačinka"),
    ("pie", "pita"), ("cake", "kolač"), ("chocolate", "čokolada"),
    ("ice cream", "sladoled"), ("honey", "med"), ("sugar", "šećer"),
    ("salt", "so"), ("pepper spice", "biber"), ("oil", "ulje"),
    ("vinegar", "sirće"), ("juice", "sok"), ("wine", "vino"),
    ("beer", "pivo"),
    # animals and nature
    ("dog", "pas"), ("cat", "mačka"), ("horse", "konj"), ("cow", "krava"),
    ("sheep", "ovca"), ("goat", "koza"), ("pig", "svinja"),
    ("chicken bird", "kokoška"), ("rooster", "petao"), ("duck", "patka"),
    ("bird", "ptica"), ("lion", "lav"), ("tiger", "tigar"), ("wolf", "vuk"),
    ("fox", "lisica"), ("bear", "medved"), ("rabbit", "zec"),
    ("mouse", "miš"), ("elephant", "slon"), ("giraffe", "žirafa"),
    ("monkey", "majmun"), ("snake", "zmija"), ("frog", "žaba"),
    ("turtle", "kornjača"), ("butterfly", "leptir"), ("bee", "pčela"),
    ("ant", "mrav"), ("spider", "pauk"), ("sun", "sunce"),
    ("moon", "mesec"), ("star", "zvezda"), ("sky", "nebo"),
    ("cloud", "oblak"), ("rain", "kiša"), ("snow", "sneg"),
    ("wind", "vetar"), ("storm", "oluja"), ("rainbow", "duga"),
    ("river", "reka"), ("lake", "jezero"), ("sea", "more"),
    ("mountain", "planina"), ("forest", "šuma"), ("tree", "drvo"),
    ("flower", "cvet"), ("grass", "trava"), ("leaf", "list"),
    ("stone", "kamen"), ("fire", "vatra"), ("earth", "zemlja"),
    # phrases with adjectives
    ("red apple", "crvena jabuka"), ("blue sky", "plavo nebo"),
    ("green grass", "zelena trava"), ("yellow sun", "žuto sunce"),
    ("black cat", "crna mačka"), ("white snow", "beli sneg"),
    ("big house", "velika kuća"), ("small dog", "mali pas"),
    ("good book", "dobra knjiga"), ("new car", "novi auto"),
    ("old house", "stara kuća"), ("fast train", "brz voz"),
    ("cold water", "hladna voda"), ("hot coffee", "vruća kafa"),
    ("happy child", "srećno dete"), ("beautiful flower", "lep cvet"),
    # verbs
    ("to eat", "jesti"), ("to drink", "piti"), ("to sleep", "spavati"),
    ("to read", "čitati"), ("to write", "pisati"), ("to speak", "govoriti"),
    ("to listen", "slušati"), ("to watch", "gledati"), ("to see", "videti"),
    ("to hear", "čuti"), ("to think", "misliti"), ("to know", "znati"),
    ("to understand", "razumeti"), ("to remember", "pamtiti"),
    ("to forget", "zaboraviti"), ("to love", "voleti"), ("to want", "želeti"),
    ("to be able to", "moći"), ("to go", "ići"), ("to come", "doći"),
    ("to run", "trčati"), ("to walk", "hodati"), ("to swim", "plivati"),
    ("to fly", "leteti"), ("to drive", "voziti"), ("to travel", "putovati"),
    ("to buy", "kupiti"), ("to sell", "prodati"), ("to help", "pomoći"),
    ("to ask", "pitati"), ("to answer", "odgovoriti"), ("to work", "raditi"),
    ("to learn", "učiti"), ("to teach", "podučavati"), ("to play", "igrati"),
    ("to sing", "pevati"), ("to dance", "plesati"), ("to cook", "kuvati"),
    ("to clean", "čistiti"), ("to open", "otvoriti"), ("to close", "zatvoriti"),
    # places and travel
    ("house", "kuća"), ("school", "škola"), ("hospital", "bolnica"),
    ("pharmacy", "apoteka"), ("bank", "banka"), ("post office", "pošta"),
    ("station", "stanica"), ("airport", "aerodrom"),
    ("bus station", "autobuska stanica"), ("train station", "železnička stanica"),
    ("hotel", "hotel"), ("restaurant", "restoran"), ("cafe", "kafić"),
    ("shop", "prodavnica"), ("market", "pijaca"), ("museum", "muzej"),
    ("library", "biblioteka"), ("park", "park"), ("street", "ulica"),
    ("square", "trg"), ("bridge", "most"), ("city", "grad"),
    ("village", "selo"), ("country", "država"), ("capital", "glavni grad"),
    ("beach", "plaža"), ("island", "ostrvo"),
    # time and weather
    ("today", "danas"), ("tomorrow", "sutra"), ("yesterday", "juče"),
    ("now", "sada"), ("later", "kasnije"), ("morning", "jutro"),
    ("afternoon", "popodne"), ("evening", "veče"), ("night", "noć"),
    ("week", "nedelja"), ("month", "mesec"), ("year", "godina"),
    ("hour", "sat"), ("minute", "minut"), ("second", "sekunda"),
    ("time", "vreme"), ("sunny", "sunčano"), ("cloudy", "oblačno"),
    ("rainy", "kišovito"), ("snowy", "snežno"), ("windy", "vetrovito"),
    ("warm", "toplo"), ("cold", "hladno"), ("hot", "vruće"),
    ("cool", "sveže"),
    # common sentences
    ("Ana is hungry.", "Ana je gladna."),
    ("The cat is sleeping.", "Mačka spava."),
    ("The dog is barking.", "Pas laje."),
    ("The sun is shining.", "Sunce sija."),
    ("It is raining.", "Pada kiša."),
    ("It is snowing.", "Pada sneg."),
    ("I like coffee.", "Volim kafu."),
    ("I like to read books.", "Volim da čitam knjige."),
    ("She is my sister.", "Ona je moja sestra."),
    ("He is my brother.", "On je moj brat."),
    ("This is my house.", "Ovo je moja kuća."),
    ("That is a big city.", "To je veliki grad."),
    ("Where is the station?", "Gde je stanica?"),
    ("Where is the hospital?", "Gde je bolnica?"),
    ("How much is this?", "Koliko je ovo?"),
    ("One coffee, please.", "Jednu kafu, molim."),
    ("The bill, please.", "Račun, molim."),
    ("Can you repeat that?", "Možeš li da ponoviš?"),
    ("Speak slowly, please.", "Govori polako, molim."),
    ("I don't speak Serbian well.", "Ne govorim dobro srpski."),
    ("Do you speak English?", "Govoriš li engleski?"),
    ("Yes, I speak a little English.", "Da, govorim malo engleski."),
    ("What does this mean?", "Šta ovo znači?"),
    ("How do you say this in Serbian?", "Kako se ovo kaže na srpskom?"),
    ("The book is on the table.", "Knjiga je na stolu."),
    ("The cat is under the table.", "Mačka je ispod stola."),
    ("The children are playing in the park.", "Deca se igraju u parku."),
    ("My mother is cooking dinner.", "Moja majka kuva večeru."),
    ("My father is reading a newspaper.", "Moj otac čita novine."),
    ("The train arrives at nine.", "Voz stiže u devet."),
    ("The weather is nice today.", "Vreme je lepo danas."),
    ("I am learning Serbian.", "Učim srpski."),
    ("Serbia is a beautiful country.", "Srbija je lepa zemlja."),
    ("Belgrade is the capital of Serbia.", "Beograd je glavni grad Srbije."),
    ("The Danube flows through Belgrade.", "Dunav protiče kroz Beograd."),
    ("I am from Novi Sad.", "Ja sam iz Novog Sada."),
    ("Today is Monday.", "Danas je ponedeljak."),
    ("Tomorrow is Tuesday.", "Sutra je utorak."),
    ("Yesterday was Sunday.", "Juče je bila nedelja."),
    ("The sky is blue.", "Nebo je plavo."),
    ("The grass is green.", "Trava je zelena."),
    ("The apple is red.", "Jabuka je crvena."),
    ("I love you.", "Volim te."),
    ("I miss you.", "Nedostaješ mi."),
]

SYNONYMS = [
    ("veliki", "ogroman"), ("mali", "sićušan"), ("lep", "divan"),
    ("brz", "hitar"), ("pametan", "mudar"), ("jak", "snažan"),
    ("dobar", "valjan"), ("srećan", "veseo"), ("topao", "vruć"),
    ("svetao", "blistav"), ("visok", "uzvišen"), ("dug", "dugačak"),
    ("širok", "prostran"), ("debeo", "krupan"), ("težak", "otežan"),
    ("čist", "uredan"), ("pun", "ispunjen"), ("bogat", "imućan"),
    ("mlad", "mladalački"), ("nov", "savremen"), ("zdrav", "čio"),
    ("miran", "tih"), ("glasan", "bučan"), ("veseo", "radostan"),
    ("tužan", "žalostan"), ("hrabar", "smeo"), ("pošten", "častan"),
    ("ljubazan", "pristojan"), ("strpljiv", "tolerantan"), ("vredan", "marljiv"),
    ("uredan", "čist"), ("tačan", "precizan"), ("siguran", "pouzdan"),
    ("jednostavan", "lak"), ("složen", "komplikovan"), ("koristan", "upotrebljiv"),
    ("važan", "bitan"), ("poznat", "slavan"), ("istinit", "tačan"),
    ("moguć", "ostvariv"), ("dozvoljen", "dopušten"), ("otvoren", "otključan"),
    ("svetao", "osvetljen"), ("taman", "mračan"), ("hladan", "studen"),
    ("slab", "nemoćan"), ("nemiran", "uznemiren"), ("prljav", "nečist"),
    ("prazan", "ispražnjen"), ("siromašan", "ubog"), ("star", "ostareo"),
    ("pokvaren", "neispravan"), ("zreo", "odrastao"), ("brz", "ekspresan"),
    ("tih", "nečujan"), ("sit", "mali"), ("kratak", "sažet"),
    ("uzak", "tesan"), ("tanak", "vitak"), ("lak", "lagan"),
    ("spor", "polagan"), ("leden", "smrznut"), ("svež", "nov"),
]

ANTONYMS = [
    ("veliki", "mali"), ("lep", "ružan"), ("brz", "spor"),
    ("pametan", "glup"), ("jak", "slab"), ("dobar", "loš"),
    ("srećan", "tužan"), ("topao", "hladan"), ("svetao", "taman"),
    ("visok", "nizak"), ("dug", "kratak"), ("širok", "uzak"),
    ("debeo", "tanak"), ("težak", "lak"), ("čist", "prljav"),
    ("pun", "prazan"), ("bogat", "siromašan"), ("mlad", "star"),
    ("nov", "star"), ("zdrav", "bolestan"), ("miran", "nemiran"),
    ("glasan", "tih"), ("veseo", "tužan"), ("hrabar", "plašljiv"),
    ("pošten", "nepošten"), ("ljubazan", "grub"), ("strpljiv", "nestrpljiv"),
    ("vredan", "lenj"), ("uredan", "neuredan"), ("tačan", "netačan"),
    ("siguran", "nesiguran"), ("jednostavan", "složen"),
    ("složen", "jednostavan"), ("koristan", "beskoristan"),
    ("važan", "nevažan"), ("poznat", "nepoznat"), ("istinit", "lažan"),
    ("moguć", "nemoguć"), ("dozvoljen", "zabranjen"),
    ("otvoren", "zatvoren"), ("svetao", "mračan"), ("topao", "leden"),
    ("vruć", "hladan"), ("svež", "pokvaren"), ("zreo", "nezreo"),
    ("jak", "krhak"), ("pun", "ispražnjen"), ("miran", "uznemiren"),
    ("tih", "bučan"), ("spor", "brz"), ("nizak", "visok"),
    ("uzak", "širok"), ("kratak", "dug"), ("tanak", "debeo"),
    ("lagan", "težak"), ("čist", "nečist"), ("prazan", "pun"),
    ("bogat", "ubog"), ("star", "mlad"), ("bolestan", "zdrav"),
]

WORD_DEFINITIONS = [
    ("kuća", "Kuća je zgrada u kojoj ljudi žive."),
    ("škola", "Škola je ustanova u kojoj deca uče."),
    ("knjiga", "Knjiga je štampano ili elektronsko izdanje sa tekstom."),
    ("voda", "Voda je tečnost koju ljudi, životinje i biljke koriste za život."),
    ("sunce", "Sunce je zvezda koja osvetljava i greje Zemlju."),
    ("mesec", "Mesec je prirodni satelit Zemlje."),
    ("reka", "Reka je prirodni tok vode koji teče ka moru ili jezeru."),
    ("planina", "Planina je visoko i strmo uzvišenje na Zemljinoj površini."),
    ("more", "More je velika slana vodena površina."),
    ("šuma", "Šuma je područje prekriveno drvećem."),
    ("grad", "Grad je veliko naseljeno mesto."),
    ("selo", "Selo je manje naseljeno mesto."),
    ("put", "Put je uređena površina po kojoj se kreću vozila i ljudi."),
    ("most", "Most je građevina koja spaja dve strane reke, doline ili puta."),
    ("prozor", "Prozor je otvor u zidu koji propušta svetlost i vazduh."),
    ("vrata", "Vrata su pokretni deo zida kojim se ulazi u prostoriju."),
    ("sto", "Sto je komad nameštaja sa ravnom površinom i nogama."),
    ("stolica", "Stolica je komad nameštaja za sedenje."),
    ("krevet", "Krevet je nameštaj na kome se spava."),
    ("olovka", "Olovka je alat za pisanje."),
    ("sveska", "Sveska je skup listova papira za pisanje."),
    ("torba", "Torba je predmet za nošenje stvari."),
    ("auto", "Auto je motorno vozilo za prevoz putnika."),
    ("voz", "Voz je vozilo koje se kreće po šinama."),
    ("avion", "Avion je vazduhoplov za prevoz putnika i robe."),
    ("brod", "Brod je plovilo za prevoz po vodi."),
    ("bicikl", "Bicikl je vozilo sa dva točka koje se pokreće pedalama."),
    ("hleb", "Hleb je pekarski proizvod od brašna, vode i kvasca."),
    ("mleko", "Mleko je bela tečnost koju proizvode sisari."),
    ("jabuka", "Jabuka je voće sa okruglim plodom."),
    ("kruška", "Kruška je voćka sa sočnim plodom kruškolikog oblika."),
    ("šljiva", "Šljiva je voćka sa okruglim plodom ljubičaste ili žute boje."),
    ("jagoda", "Jagoda je mala crvena voćka sa sitnim semenima na površini."),
    ("grožđe", "Grožđe je voće koje raste u grozdovima."),
    ("krompir", "Krompir je biljka čiji se gomolj koristi kao hrana."),
    ("šargarepa", "Šargarepa je biljka čiji se koren koristi kao hrana."),
    ("kupus", "Kupus je lisnata biljka koja se koristi u salatama i kuvanju."),
    ("paradajz", "Paradajz je crveni plod biljke iz porodice pomoćnica."),
    ("paprika", "Paprika je plod biljke koji može biti sladak ili ljut."),
    ("pas", "Pas je domaća životinja iz grupe sisara."),
    ("mačka", "Mačka je domaća životinja iz grupe sisara."),
    ("konj", "Konj je velika domaća životinja koja se koristi za jahanje i rad."),
    ("krava", "Krava je domaća životinja koja daje mleko."),
    ("ovca", "Ovca je domaća životinja koja daje vunu i mleko."),
    ("ptica", "Ptica je životinja sa perjem, krilima i kljunom."),
    ("riba", "Riba je životinja koja živi u vodi i diše na škrge."),
    ("zmija", "Zmija je gmizavac bez nogu."),
    ("žaba", "Žaba je vodozemac koji živi na vlažnim mestima."),
    ("leptir", "Leptir je insekt sa krilima koja su često šarena."),
    ("pčela", "Pčela je insekt koji proizvodi med."),
    ("drvo", "Drvo je velika biljka sa drvenastim stablom i krošnjom."),
    ("cvet", "Cvet je deo biljke koji služi za razmnožavanje."),
    ("list", "List je zeleni deo biljke u kome se odvija fotosinteza."),
    ("kiša", "Kiša je padavina u obliku kapi vode."),
    ("sneg", "Sneg je padavina u obliku ledenih kristala."),
    ("vetar", "Vetar je kretanje vazduha."),
    ("oblak", "Oblak je skup sitnih kapljica vode ili ledenih kristala u vazduhu."),
    ("nebo", "Nebo je prostor iznad Zemlje koji vidimo kada pogledamo gore."),
    ("zvezda", "Zvezda je nebesko telo koje zrači svetlost i toplotu."),
    ("planeta", "Planeta je nebesko telo koje se kreće oko zvezde."),
    ("sat", "Sat je uređaj za merenje vremena."),
    ("minut", "Minut je jedinica za vreme i ima šezdeset sekundi."),
    ("godina", "Godina je period od dvanaest meseci."),
    ("nedelja", "Nedelja je period od sedam dana."),
    ("jutro", "Jutro je deo dana od izlaska sunca do podneva."),
    ("veče", "Veče je deo dana od zalaska sunca do noći."),
    ("noć", "Noć je deo dana kada je napolju mrak."),
    ("čovek", "Čovek je ljudsko biće."),
    ("žena", "Žena je odraslo žensko ljudsko biće."),
    ("dete", "Dete je mlad ljudski organizam koji još nije odrastao."),
    ("porodica", "Porodica je zajednica roditelja i dece."),
    ("prijatelj", "Prijatelj je osoba sa kojom se družimo i kojoj verujemo."),
    ("učitelj", "Učitelj je osoba koja podučava učenike."),
    ("učenik", "Učenik je osoba koja uči u školi."),
    ("lekar", "Lekar je osoba koja leči bolesne ljude."),
    ("bolnica", "Bolnica je ustanova u kojoj se leče bolesni ljudi."),
    ("apoteka", "Apoteka je prodavnica u kojoj se kupuju lekovi."),
    ("banka", "Banka je ustanova koja čuva novac i obavlja finansijske poslove."),
    ("pošta", "Pošta je ustanova koja prenosi pisma i pakete."),
    ("prodavnica", "Prodavnica je mesto gde se kupuju robe."),
    ("pijaca", "Pijaca je mesto gde se prodaju sveže namirnice i druga roba."),
    ("muzej", "Muzej je ustanova u kojoj se čuvaju i izlažu predmeti od značaja."),
    ("biblioteka", "Biblioteka je mesto u kome se čuvaju i pozajmljuju knjige."),
    ("pozorište", "Pozorište je zgrada u kojoj se izvode predstave."),
    ("bioskop", "Bioskop je sala u kojoj se prikazuju filmovi."),
    ("film", "Film je snimljeno delo koje prikazuje priču pokretnim slikama."),
    ("pesma", "Pesma je književno ili muzičko delo sastavljeno od stihova ili melodije."),
    ("priča", "Priča je kratko književno delo koje opisuje događaje."),
    ("roman", "Roman je duže prozno književno delo."),
    ("slovo", "Slovo je znak u pismu koji predstavlja glas."),
    ("reč", "Reč je skup glasova ili slova koji ima značenje."),
    ("rečenica", "Rečenica je skup reči koje izražavaju potpunu misao."),
    ("jezik", "Jezik je sistem znakova i pravila koji ljudi koriste za sporazumevanje."),
    ("pismo", "Pismo je sistem znakova za zapisivanje jezika."),
    ("matematika", "Matematika je nauka o brojevima, oblicima i odnosima."),
    ("istorija", "Istorija je nauka o prošlim događajima."),
    ("geografija", "Geografija je nauka o Zemljinoj površini, klimi i stanovništvu."),
    ("biologija", "Biologija je nauka o živim bićima."),
    ("hemija", "Hemija je nauka o sastavu i promenama materije."),
    ("fizika", "Fizika je nauka o energiji, sili, kretanju i materiji."),
    ("muzika", "Muzika je umetnost zvuka i ritma."),
    ("umetnost", "Umetnost je ljudsko stvaralaštvo koje izražava ideje i lepotu."),
    ("sport", "Sport je fizička aktivnost koja se često izvodi kao takmičenje."),
    ("igra", "Igra je aktivnost koja se izvodi radi zabave ili takmičenja."),
    ("zdravlje", "Zdravlje je stanje u kome je organizam zdrav i funkcioniše pravilno."),
    ("bolest", "Bolest je poremećaj zdravlja koji izaziva simptome."),
    ("lek", "Lek je supstanca koja se koristi za lečenje bolesti."),
    ("hrana", "Hrana je sve što čovek jede da bi dobio energiju i hranljive materije."),
    ("vazduh", "Vazduh je smeša gasova koju udišemo."),
    ("vatra", "Vatra je proces sagorevanja koji proizvodi svetlost i toplotu."),
    ("kamen", "Kamen je tvrdi deo Zemljine kore."),
    ("zemlja", "Zemlja je planeta na kojoj živimo."),
    ("svemir", "Svemir je prostor koji obuhvata sve planete, zvezde i galaksije."),
    ("galaksija", "Galaksija je veliki sistem zvezda, gasa i prašine."),
    ("vreme", "Vreme je pojam kojim merimo tok događaja, a označava i stanje atmosfere."),
    ("novac", "Novac je sredstvo za plaćanje robe i usluga."),
    ("posao", "Posao je aktivnost kojom se ljudi bave radi zarade."),
    ("škola", "Škola je mesto gde se stiče obrazovanje."),
    ("znanje", "Znanje je skup informacija i veština koje je osoba naučila."),
    ("pitanje", "Pitanje je rečenica kojom se traži odgovor ili informacija."),
    ("odgovor", "Odgovor je reakcija na pitanje."),
    ("ideja", "Ideja je misao ili zamisao o nečemu."),
    ("plan", "Plan je unapred zamišljen način da se nešto uradi."),
    ("cilj", "Cilj je nešto što želimo da postignemo."),
    ("vreme", "Vreme je period u kome se nešto dešava."),
    ("sreća", "Sreća je osećaj zadovoljstva i radosti."),
    ("ljubav", "Ljubav je snažno osećanje privrženosti i brige."),
    ("strah", "Strah je osećaj koji nastaje kada se osećamo ugroženo."),
    ("nada", "Nada je očekivanje da će se nešto dobro dogoditi."),
    ("miran", "Miran znači bez buke, nemira ili opasnosti."),
    ("lep", "Lep znači da nešto izaziva prijatno estetsko zadovoljstvo."),
    ("brz", "Brz znači da se nešto kreće ili odvija velikom brzinom."),
    ("veliki", "Veliki znači da nešto ima veliku veličinu ili značaj."),
    ("mali", "Mali znači da nešto ima malu veličinu."),
    ("dobar", "Dobar znači da nešto ima pozitivne osobine ili je korisno."),
]

GENERAL_DEFINITIONS = [
    ("računar", "Računar je elektronski uređaj koji obrađuje podatke po uputstvima programa."),
    ("program", "Program je skup uputstava koje računar izvršava."),
    ("algoritam", "Algoritam je precizan niz koraka za rešavanje zadatka."),
    ("internet", "Internet je globalna mreža povezanih računara."),
    ("vebsajt", "Vebsajt je skup povezanih stranica dostupnih na internetu."),
    ("pretraživač", "Pretraživač je program ili servis koji pomaže da se pronađu informacije na internetu."),
    ("elektronska pošta", "Elektronska pošta je način slanja poruka preko računarske mreže."),
    ("lozinka", "Lozinka je tajna kombinacija znakova koja štiti nalog."),
    ("datoteka", "Datoteka je skup podataka sačuvan pod određenim imenom."),
    ("fajl", "Fajl je isto što i datoteka: skup podataka sačuvan pod imenom."),
    ("baza podataka", "Baza podataka je organizovan skup podataka koji se može pretraživati."),
    ("server", "Server je računar ili program koji pruža usluge drugim računarima."),
    ("klijent", "Klijent je program ili uređaj koji traži uslugu od servera."),
    ("mreža", "Mreža je skup povezanih računara ili uređaja."),
    ("bežična mreža", "Bežična mreža je mreža koja koristi radio talase umesto kablova."),
    ("softver", "Softver je skup programa i podataka koji rade na računaru."),
    ("hardver", "Hardver su fizički delovi računara."),
    ("procesor", "Procesor je deo računara koji izvršava instrukcije programa."),
    ("memorija", "Memorija je deo računara koji čuva podatke i programe."),
    ("displej", "Displej je uređaj koji prikazuje sliku ili tekst."),
    ("tastatura", "Tastatura je uređaj sa tasterima za unos teksta i komandi."),
    ("miš", "Miš je uređaj za pomeranje pokazivača i klikanje na ekranu."),
    ("operativni sistem", "Operativni sistem je program koji upravlja radom računara."),
    ("aplikacija", "Aplikacija je program namenjen za obavljanje određenih zadataka."),
    ("veštačka inteligencija", "Veštačka inteligencija je oblast računarstva koja razvija sisteme sposobne za učenje i rešavanje zadataka."),
    ("jezički model", "Jezički model je računarski model koji predviđa i generiše tekst."),
    ("algoritam", "Algoritam je niz jasno definisanih koraka za rešavanje problema."),
    ("podatak", "Podatak je pojedinačna činjenica ili vrednost koja se obrađuje."),
    ("informacija", "Informacija je podatak koji ima značenje za primaoca."),
    ("komunikacija", "Komunikacija je razmena informacija između ljudi ili uređaja."),
    ("tehnologija", "Tehnologija je primena naučnih znanja u praktične svrhe."),
    ("nauka", "Nauka je sistematsko proučavanje sveta putem posmatranja i eksperimenata."),
    ("eksperiment", "Eksperiment je kontrolisano ispitivanje koje služi da se proveri hipoteza."),
    ("hipoteza", "Hipoteza je pretpostavka koju treba proveriti."),
    ("teorija", "Teorija je objašnjenje koje je potvrđeno brojnim dokazima."),
    ("zakon", "Zakon je pravilo koje propisuje kako se nešto mora ponašati."),
    ("energija", "Energija je sposobnost tela ili sistema da izvrši rad."),
    ("sila", "Sila je uticaj koji menja kretanje ili oblik tela."),
    ("masa", "Masa je mera količine materije u telu."),
    ("težina", "Težina je sila kojom Zemlja privlači telo."),
    ("brzina", "Brzina je pređeni put u jedinici vremena."),
    ("temperatura", "Temperatura je mera toplote tela ili sredine."),
    ("gustina", "Gustina je masa jedinice zapremine."),
    ("atom", "Atom je najmanja čestica hemijskog elementa koja zadržava njegova svojstva."),
    ("molekul", "Molekul je skup povezanih atoma."),
    ("ćelija", "Ćelija je osnovna jedinica života."),
    ("organ", "Organ je deo tela sa određenom funkcijom."),
    ("sistem organa", "Sistem organa je skup organa koji zajedno obavljaju važnu funkciju."),
    ("fotosinteza", "Fotosinteza je proces kojim biljke koriste sunčevu svetlost za proizvodnju hrane."),
    ("disanje", "Disanje je proces razmene gasova između organizma i okoline."),
    ("varenje", "Varenje je proces razlaganja hrane u organizmu."),
    ("krvotok", "Krvotok je sistem kojim krv putuje kroz telo."),
    ("imunitet", "Imunitet je sposobnost organizma da se brani od bolesti."),
    ("vakcina", "Vakcina je sredstvo koje pomaže imunom sistemu da prepozna i savlada uzročnika bolesti."),
    ("bakterija", "Bakterija je jednoćelijski organizam."),
    ("virus", "Virus je sitna čestica koja se razmnožava unutar živih ćelija."),
    ("gljiva", "Gljiva je živi organizam koji nije ni biljka ni životinja."),
    ("sisar", "Sisar je životinja koja hrani mladunčad mlekom."),
    ("ptica", "Ptica je životinja sa perjem i krilima."),
    ("gmizavac", "Gmizavac je životinja hladne krvi sa suvom kožom i ljuskama."),
    ("vodozemac", "Vodozemac je životinja koja deo života provodi u vodi, a deo na kopnu."),
    ("insekt", "Insekt je mala životinja sa šest nogu i obično tri dela tela."),
    ("stanište", "Stanište je mesto na kome živi određena biljna ili životinjska vrsta."),
    ("ekosistem", "Ekosistem je zajednica živih bića i njihove nežive okoline."),
    ("klima", "Klima je dugoročno prosečno stanje vremena na nekom području."),
    ("atmosfera", "Atmosfera je sloj gasova koji obavija Zemlju."),
    ("gravitacija", "Gravitacija je sila kojom se tela privlače."),
    ("svetlost", "Svetlost je elektromagnetno zračenje koje naše oko može da vidi."),
    ("zvuk", "Zvuk je mehanički talas koji se širi kroz materiju."),
    ("toplota", "Toplota je oblik energije koji prelazi sa toplijeg na hladnije telo."),
    ("struja", "Električna struja je kretanje naelektrisanih čestica kroz provodnik."),
    ("magnet", "Magnet je telo koje privlači gvožđe i neke druge materijale."),
    ("hemijska reakcija", "Hemijska reakcija je proces u kome se supstance menjaju i stvaraju nove."),
    ("kiselina", "Kiselina je supstanca koja u vodi daje jone vodonika."),
    ("baza", "Baza je supstanca koja u vodi daje hidroksidne jone."),
    ("so", "So je hemijsko jedinjenje nastalo reakcijom kiseline i baze."),
    ("rastvor", "Rastvor je mešavina u kojoj je jedna supstanca ravnomerno raspoređena u drugoj."),
    ("jedinjenje", "Jedinjenje je supstanca sastavljena od dva ili više hemijskih elemenata."),
    ("element", "Element je čista supstanca sastavljena od samo jedne vrste atoma."),
    ("periodni sistem", "Periodni sistem je tabela koja raspoređuje hemijske elemente po atomskom broju."),
    ("planeta", "Planeta je nebesko telo koje se kreće oko zvezde i ima dovoljnu masu da bude približno okruglo."),
    ("satelit", "Satelit je telo koje se kreće oko planete ili uređaj u orbiti oko Zemlje."),
    ("kometa", "Kometa je ledeno nebesko telo koje pri približavanju Suncu razvija rep."),
    ("asteroid", "Asteroid je stena koja se kreće oko Sunca."),
    ("meteor", "Meteor je svetlosna pojava koja nastaje kada meteoroid uđe u atmosferu."),
    ("galaksija", "Galaksija je ogroman sistem zvezda, gasa i prašine."),
    ("Sunčev sistem", "Sunčev sistem je skup Sunca i svih nebeskih tela koja se kreću oko njega."),
    ("univerzum", "Univerzum je sve što postoji: prostor, vreme, materija i energija."),
    ("demokratija", "Demokratija je oblik vladavine u kome građani biraju svoje predstavnike."),
    ("republika", "Republika je država u kojoj je vrhovna vlast izabrana i ograničena ustavom."),
    ("monarhija", "Monarhija je oblik vladavine u kome je na čelu države monarh."),
    ("ustav", "Ustav je najviši pravni akt jedne države."),
    ("zakon", "Zakon je opšti pravni akt koji donosi nadležni organ."),
    ("pravo", "Pravo je skup pravila koja uređuju odnose u društvu."),
    ("građanin", "Građanin je pripadnik jedne države sa pravima i obavezama."),
    ("ekonomija", "Ekonomija je nauka o proizvodnji, razmeni i potrošnji dobara i usluga."),
    ("inflacija", "Inflacija je opšti rast cena roba i usluga tokom vremena."),
    ("budžet", "Budžet je plan prihoda i rashoda za određeni period."),
    ("porez", "Porez je obavezan novčani doprinos koji građani i firme plaćaju državi."),
    ("tržište", "Tržište je mesto ili sistem gde se susreću ponuda i potražnja."),
    ("ponuda", "Ponuda je količina robe ili usluge koju prodavci nude po određenoj ceni."),
    ("potražnja", "Potražnja je količina robe ili usluge koju kupci žele da kupe."),
    ("kredit", "Kredit je pozajmljen novac koji se vraća uz kamatu."),
    ("kamata", "Kamata je naknada koju dužnik plaća za pozajmljeni novac."),
    ("osiguranje", "Osiguranje je ugovor kojim se društvo obavezuje da nadoknadi štetu."),
    ("kultura", "Kultura je skup običaja, verovanja, umetnosti i navika jedne zajednice."),
    ("tradicija", "Tradicija je običaj ili verovanje koje se prenosi s generacije na generaciju."),
    ("religija", "Religija je sistem verovanja i obreda koji povezuje ljude sa svetim."),
    ("filozofija", "Filozofija je disciplina koja se bavi osnovnim pitanjima postojanja, znanja i vrednosti."),
    ("psihologija", "Psihologija je nauka o ponašanju i mentalnim procesima."),
    ("sociologija", "Sociologija je nauka o društvu i društvenim odnosima."),
    ("antropologija", "Antropologija je nauka o čoveku, kulturama i društvima."),
    ("arheologija", "Arheologija je nauka koja proučava prošlost kroz materijalne ostatke."),
    ("lingvistika", "Lingvistika je nauka o jeziku."),
    ("gramatika", "Gramatika je skup pravila o građi i upotrebi jezika."),
    ("pravopis", "Pravopis je skup pravila o pravilnom pisanju reči i znakova."),
    ("dijalekat", "Dijalekat je govorna varijanta jezika karakteristična za jedno područje."),
    ("prevod", "Prevod je tekst prenesen iz jednog jezika u drugi."),
    ("sinonim", "Sinonim je reč koja ima isto ili slično značenje kao druga reč."),
    ("antonim", "Antonim je reč suprotnog značenja."),
    ("metafora", "Metafora je preneseno značenje zasnovano na sličnosti između pojmova."),
    ("poređenje", "Poređenje je stilska figura koja upoređuje dva pojma pomoću reči kao ili kako."),
    ("metafora", "Metafora je izraz koji prenosi značenje sa jednog pojma na drugi po sličnosti."),
    ("biografija", "Biografija je pisani opis života jedne osobe."),
    ("roman", "Roman je duže prozno književno delo sa razvijenom radnjom i likovima."),
    ("pesma", "Pesma je književno delo u stihu, često sa rimom i ritmom."),
    ("drama", "Drama je književno delo namenjeno izvođenju na sceni."),
    ("pozorište", "Pozorište je umetnost izvođenja predstava pred publikom."),
    ("film", "Film je umetnost pokretnih slika i zvuka."),
    ("muzika", "Muzika je umetnost organizovanog zvuka."),
    ("slikarstvo", "Slikarstvo je likovna umetnost koja koristi boje na površini."),
    ("skulptura", "Skulptura je likovno delo izrađeno u tri dimenzije."),
    ("arhitektura", "Arhitektura je umetnost i nauka projektovanja građevina."),
    ("sport", "Sport je fizička aktivnost organizovana radi takmičenja i zdravlja."),
    ("fudbal", "Fudbal je timski sport u kome dve ekipe pokušavaju da ubace loptu u gol."),
    ("košarka", "Košarka je timski sport u kome se lopta ubacuje u koš."),
    ("tenis", "Tenis je sport u kome igrači reketom prebacuju lopticu preko mreže."),
    ("odbojka", "Odbojka je timski sport u kome se lopta prebacuje preko mreže rukama."),
    ("plivanje", "Plivanje je sport i veština kretanja kroz vodu."),
    ("atletika", "Atletika je skup sportova koji obuhvata trčanje, skakanje i bacanje."),
    ("olimpijske igre", "Olimpijske igre su najveće međunarodno sportsko takmičenje koje se održava svake četiri godine."),
    ("zdravlje", "Zdravlje je stanje potpunog fizičkog, mentalnog i socijalnog blagostanja."),
    ("higijena", "Higijena je skup mera za očuvanje čistoće i zdravlja."),
    ("ishrana", "Ishrana je način na koji se hranimo i unosimo hranljive materije."),
    ("vitamin", "Vitamin je organsko jedinjenje koje je organizmu potrebno u malim količinama."),
    ("mineral", "Mineral je neorganska supstanca koja je potrebna organizmu za normalno funkcionisanje."),
    ("protein", "Protein je hranljiva materija građena od aminokiselina."),
    ("ugljeni hidrat", "Ugljeni hidrat je hranljiva materija koja organizmu daje energiju."),
    ("mast", "Mast je hranljiva materija koja služi kao izvor energije i zaštita organizma."),
    ("vlakna", "Vlakna su biljni delovi hrane koje organizam ne može da svari, ali pomažu varenju."),
    ("kalorija", "Kalorija je jedinica za količinu energije koju hrana sadrži."),
    ("dehidratacija", "Dehidratacija je stanje kada organizam izgubi previše vode."),
    ("imunizacija", "Imunizacija je stvaranje zaštite organizma od bolesti, najčešće vakcinom."),
    ("simptom", "Simptom je znak bolesti koji pacijent oseća ili pokazuje."),
    ("dijagnoza", "Dijagnoza je utvrđivanje bolesti na osnovu simptoma i pregleda."),
    ("terapija", "Terapija je način lečenja bolesti."),
    ("recept", "Recept je lekarsko uputstvo za izdavanje i upotrebu leka."),
    ("prva pomoć", "Prva pomoć je skup postupaka kojima se pomaže povređenom ili bolesnom do dolaska lekara."),
    ("hitna pomoć", "Hitna pomoć je služba koja pruža brzu medicinsku pomoć u vanrednim situacijama."),
    ("policija", "Policija je služba koja štiti građane i održava red."),
    ("vatrogasci", "Vatrogasci su služba koja gasi požare i pomaže u nesrećama."),
    ("ambulanta", "Ambulanta je zdravstvena ustanova za preglede i manje intervencije."),
    ("dom zdravlja", "Dom zdravlja je zdravstvena ustanova za primarnu zdravstvenu zaštitu."),
    ("apoteka", "Apoteka je mesto gde se izdaju lekovi."),
    ("putovanje", "Putovanje je kretanje sa jednog mesta na drugo."),
    ("turizam", "Turizam je privredna delatnost koja obuhvata putovanja i boravak posetilaca."),
    ("viza", "Viza je dozvola za ulazak u stranu državu."),
    ("pasoš", "Pasoš je javna isprava koja dokazuje identitet i državljanstvo u inostranstvu."),
    ("aerodrom", "Aerodrom je mesto gde avioni uzleću i sleću."),
    ("železnička stanica", "Železnička stanica je mesto gde vozovi staju i gde putnici ulaze i izlaze."),
    ("autobuska stanica", "Autobuska stanica je mesto gde autobusi staju i gde putnici ulaze i izlaze."),
    ("saobraćaj", "Saobraćaj je kretanje vozila, ljudi i robe po putevima."),
    ("vozilo", "Vozilo je naprava za prevoz putnika ili robe."),
    ("bicikl", "Bicikl je vozilo na dva točka koje se pokreće pedalama."),
    ("motocikl", "Motocikl je vozilo na dva točka sa motorom."),
    ("automobil", "Automobil je motorno vozilo za prevoz putnika."),
    ("autobus", "Autobus je veliko motorno vozilo za prevoz putnika."),
    ("kamion", "Kamion je motorno vozilo za prevoz robe."),
    ("voz", "Voz je vozilo koje se kreće po šinama."),
    ("brod", "Brod je plovilo za prevoz putnika ili robe po vodi."),
    ("avion", "Avion je vazduhoplov za prevoz putnika ili robe kroz vazduh."),
]

# (category, subcategory, question, answer)
_DRAFT_FACTS = [
    # geography
    ("geography", "okeani", "Koji je najveći okean na svetu?", "Pacifik je najveći okean na svetu."),
    ("geography", "okeani", "Koji je najdublji okean na svetu?", "Pacifik je najdublji okean na svetu."),
    ("geography", "okeani", "Koji okean se nalazi između Amerike i Evrope?", "Atlantski okean se nalazi između Amerike i Evrope."),
    ("geography", "okeani", "Koji okean se nalazi između Afrike, Azije i Australije?", "Indijski okean se nalazi između Afrike, Azije i Australije."),
    ("geography", "okeani", "Koji okean okružuje Antarktik?", "Južni okean okružuje Antarktik."),
    ("geography", "okeani", "Koji okean se nalazi na krajnjem severu Zemlje?", "Arktički okean se nalazi na krajnjem severu Zemlje."),
    ("geography", "kontinenti", "Koji je najveći kontinent na svetu?", "Azija je najveći kontinent na svetu."),
    ("geography", "kontinenti", "Koji je najmanji kontinent na svetu?", "Australija je najmanji kontinent na svetu."),
    ("geography", "kontinenti", "Koji je najhladniji kontinent na svetu?", "Antarktik je najhladniji kontinent na svetu."),
    ("geography", "kontinenti", "Koji kontinent ima najviše stanovnika?", "Azija ima najviše stanovnika."),
    ("geography", "kontinenti", "Na kom kontinentu se nalazi Srbija?", "Srbija se nalazi u Evropi."),
    ("geography", "kontinenti", "Na kom kontinentu se nalazi Egipat?", "Egipat se nalazi u Africi."),
    ("geography", "kontinenti", "Na kom kontinentu se nalazi Brazil?", "Brazil se nalazi u Južnoj Americi."),
    ("geography", "kontinenti", "Na kom kontinentu se nalazi Kanada?", "Kanada se nalazi u Severnoj Americi."),
    ("geography", "kontinenti", "Na kom kontinentu se nalazi Australija?", "Australija se nalazi u Australiji i Okeaniji."),
    ("geography", "planine", "Koji je najviši vrh na svetu?", "Mont Everest je najviši vrh na svetu."),
    ("geography", "planine", "Koja je najviša planina u Africi?", "Kilimandžaro je najviša planina u Africi."),
    ("geography", "planine", "Koja je najviša planina u Evropi?", "Elbrus je najviša planina u Evropi."),
    ("geography", "planine", "Koja je najviša planina u Severnoj Americi?", "Denali je najviša planina u Severnoj Americi."),
    ("geography", "planine", "Koja je najviša planina u Južnoj Americi?", "Akonkagva je najviša planina u Južnoj Americi."),
    ("geography", "planine", "Koji je najviši vrh Alpa?", "Mon Blan je najviši vrh Alpa."),
    ("geography", "planine", "Koja planina je poznata kao krov sveta?", "Himalaji su poznati kao krov sveta."),
    ("geography", "reke", "Koja je najduža reka u Africi?", "Nil je najduža reka u Africi."),
    ("geography", "reke", "Koja reka ima najveći protok vode na svetu?", "Amazon ima najveći protok vode na svetu."),
    ("geography", "reke", "Koja je najduža reka u Aziji?", "Jangce je najduža reka u Aziji."),
    ("geography", "reke", "Koja je najduža reka u Evropi?", "Volga je najduža reka u Evropi."),
    ("geography", "reke", "Koja reka protiče kroz Pariz?", "Sena protiče kroz Pariz."),
    ("geography", "reke", "Koja reka protiče kroz London?", "Temza protiče kroz London."),
    ("geography", "reke", "Koja reka protiče kroz Rim?", "Tibar protiče kroz Rim."),
    ("geography", "reke", "Koja reka protiče kroz Kairo?", "Nil protiče kroz Kairo."),
    ("geography", "reke", "Koja reka protiče kroz Budimpeštu?", "Dunav protiče kroz Budimpeštu."),
    ("geography", "reke", "Koja reka protiče kroz Beč?", "Dunav protiče kroz Beč."),
    ("geography", "reke", "Koja reka protiče kroz Prag?", "Vltava protiče kroz Prag."),
    ("geography", "reke", "Koja reka protiče kroz Moskvu?", "Moskva protiče kroz Moskvu."),
    ("geography", "reke", "Koja reka protiče kroz Vašington?", "Potomak protiče kroz Vašington."),
    ("geography", "reke", "Koja reka protiče kroz Bagdad?", "Tigar protiče kroz Bagdad."),
    ("geography", "reke", "Koja reka protiče kroz Beograd?", "Sava i Dunav protiču kroz Beograd."),
    ("geography", "reke", "Koja reka protiče kroz Novi Sad?", "Dunav protiče kroz Novi Sad."),
    ("geography", "reke", "Koja reka protiče kroz Niš?", "Nišava protiče kroz Niš."),
    ("geography", "reke", "Koja reka protiče kroz Kragujevac?", "Lepenica protiče kroz Kragujevac."),
    ("geography", "reke", "Koja reka protiče kroz Šabac?", "Sava protiče kroz Šabac."),
    ("geography", "reke", "Koja reka protiče kroz Užice?", "Đetinja protiče kroz Užice."),
    ("geography", "reke", "Koja reka protiče kroz Valjevo?", "Kolubara protiče kroz Valjevo."),
    ("geography", "jezera", "Koje je najveće jezero na svetu?", "Kaspijsko jezero je najveće jezero na svetu."),
    ("geography", "jezera", "Koje je najdublje jezero na svetu?", "Bajkalsko jezero je najdublje jezero na svetu."),
    ("geography", "jezera", "Koje je najveće slatkovodno jezero u Evropi?", "Ladoško jezero je najveće slatkovodno jezero u Evropi."),
    ("geography", "jezera", "Koje jezero se nalazi u Rusiji i najdublje je na svetu?", "Bajkalsko jezero se nalazi u Rusiji i najdublje je na svetu."),
    ("geography", "pustinje", "Koja je najveća vruća pustinja na svetu?", "Sahara je najveća vruća pustinja na svetu."),
    ("geography", "pustinje", "Koja je najsušnija pustinja na svetu?", "Atakama je najsušnija pustinja na svetu."),
    ("geography", "pustinje", "Koja pustinja se nalazi u Mongoliji i Kini?", "Gobi se nalazi u Mongoliji i Kini."),
    ("geography", "pustinje", "Koja pustinja se nalazi u južnoj Africi?", "Kalahari se nalazi u južnoj Africi."),
    ("geography", "ostrva", "Koje je najveće ostrvo na svetu?", "Grenland je najveće ostrvo na svetu."),
    ("geography", "ostrva", "Koje je najveće ostrvo u Sredozemnom moru?", "Sicilija je najveće ostrvo u Sredozemnom moru."),
    ("geography", "ostrva", "Koje ostrvo se nalazi jugoistočno od Afrike?", "Madagaskar se nalazi jugoistočno od Afrike."),
    ("geography", "ostrva", "Koje ostrvo je poznato po kipovima Moai?", "Uskršnje ostrvo je poznato po kipovima Moai."),
    ("geography", "mora", "Koje more se nalazi između Evrope i Afrike?", "Sredozemno more se nalazi između Evrope i Afrike."),
    ("geography", "mora", "Koje more se nalazi između Italije i Balkana?", "Jadransko more se nalazi između Italije i Balkana."),
    ("geography", "mora", "Koje more se nalazi između Evrope i Turske?", "Crno more se nalazi između Evrope i Turske."),
    ("geography", "mora", "Koje more je najslanije na svetu?", "Mrtvo more je najslanije na svetu."),
    ("geography", "mora", "Koje more se nalazi između Afrike i Arabijskog poluostrva?", "Crveno more se nalazi između Afrike i Arabijskog poluostrva."),
    ("geography", "moreuzi", "Koji moreuz spaja Crno more i Sredozemno more?", "Moreuz Bosfor i Dardaneli spajaju Crno more i Sredozemno more."),
    ("geography", "moreuzi", "Koji moreuz razdvaja Evropu i Afriku?", "Gibraltarski moreuz razdvaja Evropu i Afriku."),
    ("geography", "poluostrva", "Koje poluostrvo se nalazi u jugoistočnoj Evropi?", "Balkansko poluostrvo se nalazi u jugoistočnoj Evropi."),
    ("geography", "poluostrva", "Koje poluostrvo se nalazi u jugozapadnoj Evropi?", "Iberijsko poluostrvo se nalazi u jugozapadnoj Evropi."),
    ("geography", "poluostrva", "Koje poluostrvo se nalazi u severnoj Evropi?", "Skandinavsko poluostrvo se nalazi u severnoj Evropi."),
    ("geography", "vodopadi", "Koji je najviši vodopad na svetu?", "Anđeoski vodopad je najviši vodopad na svetu."),
    ("geography", "vodopadi", "Koji vodopad se nalazi na granici SAD i Kanade?", "Niagara se nalazi na granici SAD i Kanade."),
    ("geography", "geografija_sveta", "Koja država ima najveću površinu na svetu?", "Rusija ima najveću površinu na svetu."),
    ("geography", "geografija_sveta", "Koja je najmanja država na svetu?", "Vatikan je najmanja država na svetu."),
    ("geography", "geografija_sveta", "Koja država ima najviše stanovnika na svetu?", "Indija ima najviše stanovnika na svetu."),
    ("geography", "geografija_sveta", "Koja država se nalazi na dva kontinenta, u Evropi i Aziji?", "Turska se nalazi na dva kontinenta, u Evropi i Aziji."),
    ("geography", "geografija_sveta", "Koja zemlja je poznata kao zemlja izlazećeg sunca?", "Japan je poznat kao zemlja izlazećeg sunca."),
    ("geography", "geografija_sveta", "Koja zemlja ima oblik čizme?", "Italija ima oblik čizme."),
    ("geography", "geografija_sveta", "Koja država se sastoji od dva glavna ostrva?", "Novi Zeland se sastoji od dva glavna ostrva."),
    ("geography", "geografija_sveta", "Koja država je poznata po kanalima i gondolama?", "Italija, posebno Venecija, poznata je po kanalima i gondolama."),
    ("geography", "geografija_sveta", "Koji grad je poznat kao Večni grad?", "Rim je poznat kao Večni grad."),
    ("geography", "geografija_sveta", "Koji grad je poznat kao Grad svetlosti?", "Pariz je poznat kao Grad svetlosti."),
    ("geography", "geografija_sveta", "Koji grad se nalazi na dva kontinenta?", "Istanbul se nalazi na dva kontinenta, u Evropi i Aziji."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Ujedinjenih Arapskih Emirata?", "Abu Dabi je glavni grad Ujedinjenih Arapskih Emirata."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Kanade?", "Otava je glavni grad Kanade."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Australije?", "Kanbera je glavni grad Australije."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Turske?", "Ankara je glavni grad Turske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Brazila?", "Brazilija je glavni grad Brazila."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Švajcarske?", "Bern je glavni grad Švajcarske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Maroka?", "Rabat je glavni grad Maroka."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Vijetnama?", "Hanoj je glavni grad Vijetnama."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Tajlanda?", "Bangkok je glavni grad Tajlanda."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Indonezije?", "Džakarta je glavni grad Indonezije."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Argentine?", "Buenos Ajres je glavni grad Argentine."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Čilea?", "Santjago je glavni grad Čilea."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Perua?", "Lima je glavni grad Perua."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Kenije?", "Najrobi je glavni grad Kenije."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Etiopije?", "Adis Abeba je glavni grad Etiopije."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Islanda?", "Rejkjavik je glavni grad Islanda."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Norveške?", "Oslo je glavni grad Norveške."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Finske?", "Helsinki je glavni grad Finske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Poljske?", "Varšava je glavni grad Poljske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Mađarske?", "Budimpešta je glavni grad Mađarske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Rumunije?", "Bukurešt je glavni grad Rumunije."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Bugarske?", "Sofija je glavni grad Bugarske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Grčke?", "Atina je glavni grad Grčke."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Hrvatske?", "Zagreb je glavni grad Hrvatske."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Slovenije?", "Ljubljana je glavni grad Slovenije."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Bosne i Hercegovine?", "Sarajevo je glavni grad Bosne i Hercegovine."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Crne Gore?", "Podgorica je glavni grad Crne Gore."),
    ("geography", "geografija_sveta", "Koji grad je glavni grad Severne Makedonije?", "Skoplje je glavni grad Severne Makedonije."),
    # science
    ("science", "astronomija", "Koliko planeta ima Sunčev sistem?", "Sunčev sistem ima osam planeta."),
    ("science", "astronomija", "Koja planeta je najbliža Suncu?", "Merkur je najbliža planeta Suncu."),
    ("science", "astronomija", "Koja planeta je najveća u Sunčevom sistemu?", "Jupiter je najveća planeta u Sunčevom sistemu."),
    ("science", "astronomija", "Koja planeta je najmanja u Sunčevom sistemu?", "Merkur je najmanja planeta u Sunčevom sistemu."),
    ("science", "astronomija", "Koja planeta je poznata kao crvena planeta?", "Mars je poznat kao crvena planeta."),
    ("science", "astronomija", "Koja planeta je poznata po prstenovima?", "Saturn je poznat po prstenovima."),
    ("science", "astronomija", "Koja planeta je najudaljenija od Sunca?", "Neptun je najudaljenija planeta od Sunca."),
    ("science", "astronomija", "Koja planeta je najtoplija u Sunčevom sistemu?", "Venera je najtoplija planeta u Sunčevom sistemu."),
    ("science", "astronomija", "Koja planeta ima jedan prirodni satelit?", "Zemlja ima jedan prirodni satelit, Mesec."),
    ("science", "astronomija", "Koja planeta ima dva satelita, Fobos i Deimos?", "Mars ima dva satelita, Fobos i Deimos."),
    ("science", "astronomija", "Koja planeta ima Veliku crvenu pegu?", "Jupiter ima Veliku crvenu pegu."),
    ("science", "astronomija", "Koja planeta rotira skoro na strani?", "Uran rotira skoro na strani."),
    ("science", "astronomija", "Šta je Sunce?", "Sunce je zvezda u centru Sunčevog sistema."),
    ("science", "astronomija", "Šta je Mesec?", "Mesec je prirodni satelit Zemlje."),
    ("science", "astronomija", "Šta je galaksija?", "Galaksija je veliki sistem zvezda, gasa i prašine."),
    ("science", "astronomija", "U kojoj galaksiji se nalazi Zemlja?", "Zemlja se nalazi u galaksiji Mlečni put."),
    ("science", "astronomija", "Koliko svetlost putuje u sekundi?", "Svetlost putuje brzinom od približno 300.000 kilometara u sekundi."),
    ("science", "astronomija", "Šta je kometa?", "Kometa je ledeno nebesko telo koje pri približavanju Suncu razvija rep."),
    ("science", "astronomija", "Šta je asteroid?", "Asteroid je stena koja se kreće oko Sunca."),
    ("science", "astronomija", "Šta je meteor?", "Meteor je svetlosna pojava koja nastaje kada meteoroid uđe u atmosferu."),
    ("science", "fizika", "Šta je gravitacija?", "Gravitacija je sila kojom se tela privlače."),
    ("science", "fizika", "Šta je sila?", "Sila je uticaj koji menja kretanje ili oblik tela."),
    ("science", "fizika", "Šta je energija?", "Energija je sposobnost tela ili sistema da izvrši rad."),
    ("science", "fizika", "Šta je masa?", "Masa je mera količine materije u telu."),
    ("science", "fizika", "Šta je težina?", "Težina je sila kojom Zemlja privlači telo."),
    ("science", "fizika", "Šta je brzina?", "Brzina je pređeni put u jedinici vremena."),
    ("science", "fizika", "Šta je temperatura?", "Temperatura je mera toplote tela ili sredine."),
    ("science", "fizika", "Šta je svetlost?", "Svetlost je elektromagnetno zračenje koje naše oko može da vidi."),
    ("science", "fizika", "Šta je zvuk?", "Zvuk je mehanički talas koji se širi kroz materiju."),
    ("science", "fizika", "Šta je toplota?", "Toplota je oblik energije koji prelazi sa toplijeg na hladnije telo."),
    ("science", "fizika", "Šta je električna struja?", "Električna struja je kretanje naelektrisanih čestica kroz provodnik."),
    ("science", "fizika", "Šta je magnet?", "Magnet je telo koje privlači gvožđe i neke druge materijale."),
    ("science", "fizika", "Koliko agregatnih stanja ima voda?", "Voda ima tri agregatna stanja: čvrsto, tečno i gasovito."),
    ("science", "fizika", "Na kojoj temperaturi ključa voda na nivou mora?", "Voda ključa na 100 °C na nivou mora."),
    ("science", "fizika", "Na kojoj temperaturi se led topi?", "Led se topi na 0 °C."),
    ("science", "hemija", "Šta je atom?", "Atom je najmanja čestica hemijskog elementa koja zadržava njegova svojstva."),
    ("science", "hemija", "Šta je molekul?", "Molekul je skup povezanih atoma."),
    ("science", "hemija", "Šta je hemijska reakcija?", "Hemijska reakcija je proces u kome se supstance menjaju i stvaraju nove."),
    ("science", "hemija", "Šta je kiselina?", "Kiselina je supstanca koja u vodi daje jone vodonika."),
    ("science", "hemija", "Šta je baza?", "Baza je supstanca koja u vodi daje hidroksidne jone."),
    ("science", "hemija", "Šta je so?", "So je hemijsko jedinjenje nastalo reakcijom kiseline i baze."),
    ("science", "hemija", "Šta je rastvor?", "Rastvor je mešavina u kojoj je jedna supstanca ravnomerno raspoređena u drugoj."),
    ("science", "hemija", "Šta je hemijsko jedinjenje?", "Hemijsko jedinjenje je supstanca sastavljena od dva ili više hemijskih elemenata."),
    ("science", "hemija", "Šta je hemijski element?", "Hemijski element je čista supstanca sastavljena od samo jedne vrste atoma."),
    ("science", "hemija", "Šta je periodni sistem?", "Periodni sistem je tabela koja raspoređuje hemijske elemente po atomskom broju."),
    ("science", "hemija", "Koji gas biljke koriste za fotosintezu?", "Biljke koriste ugljen-dioksid za fotosintezu."),
    ("science", "hemija", "Koji gas biljke oslobađaju tokom fotosinteze?", "Biljke oslobađaju kiseonik tokom fotosinteze."),
    ("science", "hemija", "Koji je najrasprostranjeniji gas u Zemljinoj atmosferi?", "Azot je najrasprostranjeniji gas u Zemljinoj atmosferi."),
    ("science", "hemija", "Koji gas je neophodan za disanje ljudi?", "Kiseonik je neophodan za disanje ljudi."),
    ("science", "biologija", "Šta je ćelija?", "Ćelija je osnovna jedinica života."),
    ("science", "biologija", "Šta je fotosinteza?", "Fotosinteza je proces kojim biljke koriste sunčevu svetlost za proizvodnju hrane."),
    ("science", "biologija", "Šta je disanje?", "Disanje je proces razmene gasova između organizma i okoline."),
    ("science", "biologija", "Šta je varenje?", "Varenje je proces razlaganja hrane u organizmu."),
    ("science", "biologija", "Šta je krvotok?", "Krvotok je sistem kojim krv putuje kroz telo."),
    ("science", "biologija", "Šta je imunitet?", "Imunitet je sposobnost organizma da se brani od bolesti."),
    ("science", "biologija", "Šta je bakterija?", "Bakterija je jednoćelijski organizam."),
    ("science", "biologija", "Šta je virus?", "Virus je sitna čestica koja se razmnožava unutar živih ćelija."),
    ("science", "biologija", "Šta je gljiva?", "Gljiva je živi organizam koji nije ni biljka ni životinja."),
    ("science", "biologija", "Šta je sisar?", "Sisar je životinja koja hrani mladunčad mlekom."),
    ("science", "biologija", "Šta je vodozemac?", "Vodozemac je životinja koja deo života provodi u vodi, a deo na kopnu."),
    ("science", "biologija", "Šta je gmizavac?", "Gmizavac je životinja hladne krvi sa suvom kožom i ljuskama."),
    ("science", "biologija", "Šta je insekt?", "Insekt je mala životinja sa šest nogu i obično tri dela tela."),
    ("science", "biologija", "Šta je ekosistem?", "Ekosistem je zajednica živih bića i njihove nežive okoline."),
    ("science", "biologija", "Koja životinja je najveća na svetu?", "Plavi kit je najveća životinja na svetu."),
    ("science", "biologija", "Koja je najbrža kopnena životinja?", "Gepard je najbrža kopnena životinja."),
    ("science", "biologija", "Koja je najviša životinja na svetu?", "Žirafa je najviša životinja na svetu."),
    ("science", "biologija", "Koja je najveća ptica na svetu?", "Noj je najveća ptica na svetu."),
    ("science", "biologija", "Koja ptica ne može da leti, a najveća je?", "Noj je najveća ptica koja ne može da leti."),
    ("science", "biologija", "Koja životinja je poznata kao kralj životinja?", "Lav je poznat kao kralj životinja."),
    ("science", "biologija", "Čime se hrani panda?", "Panda se hrani uglavnom bambusom."),
    ("science", "biologija", "Da li je kit sisar?", "Da, kit je sisar."),
    ("science", "biologija", "Da li je pingvin ptica?", "Da, pingvin je ptica."),
    ("science", "biologija", "Da li je slepi miš ptica?", "Ne, slepi miš je sisar."),
    ("science", "biologija", "Da li je ajkula riba?", "Da, ajkula je riba."),
    ("science", "biologija", "Da li je žaba vodozemac?", "Da, žaba je vodozemac."),
    ("science", "biologija", "Da li je kornjača gmizavac?", "Da, kornjača je gmizavac."),
    ("science", "biologija", "Da li je pauk insekt?", "Ne, pauk je paukoobrazno, a ne insekt."),
    ("science", "biologija", "Koliko nogu ima insekt?", "Insekt ima šest nogu."),
    ("science", "biologija", "Koliko nogu ima pauk?", "Pauk ima osam nogu."),
    ("science", "telo", "Koji organ pumpa krv kroz telo?", "Srce pumpa krv kroz telo."),
    ("science", "telo", "Koji organ služi za disanje?", "Pluća služe za disanje."),
    ("science", "telo", "Koji organ upravlja telom?", "Mozak upravlja telom."),
    ("science", "telo", "Koji organ vardi hranu?", "Želudac vardi hranu."),
    ("science", "telo", "Koji organ filtrira krv?", "Bubrezi filtriraju krv."),
    ("science", "telo", "Koji organ proizvodi žuč?", "Jetra proizvodi žuč."),
    ("science", "telo", "Koji je najveći organ ljudskog tela?", "Koža je najveći organ ljudskog tela."),
    ("science", "telo", "Koliko kostiju ima odrastao čovek?", "Odrastao čovek ima 206 kostiju."),
    ("science", "telo", "Koliko zuba ima odrastao čovek?", "Odrastao čovek obično ima 32 zuba."),
    ("science", "telo", "Koliko komora ima ljudsko srce?", "Ljudsko srce ima četiri komore."),
    ("science", "telo", "Šta je kičma?", "Kičma je niz pršljenova koji podržava telo i štiti kičmenu moždinu."),
    ("science", "telo", "Šta je lobanja?", "Lobanja je koštani deo glave koji štiti mozak."),
    ("science", "telo", "Šta je krv?", "Krv je tečno tkivo koje prenosi kiseonik i hranljive materije kroz telo."),
    ("science", "telo", "Šta je nerv?", "Nerv je snop vlakana koji prenosi signale između mozga i tela."),
    ("science", "telo", "Šta je mišić?", "Mišić je tkivo koje se skuplja i omogućava kretanje."),
    ("science", "telo", "Šta je kost?", "Kost je čvrsto tkivo koje gradi skelet."),
    ("science", "telo", "Šta je koža?", "Koža je spoljašnji pokrivač tela."),
    ("science", "telo", "Šta je pluća?", "Pluća su organi u kojima se odvija razmena gasova."),
    ("science", "telo", "Šta je srce?", "Srce je mišićni organ koji pumpa krv."),
    ("science", "telo", "Šta je mozak?", "Mozak je organ centralnog nervnog sistema koji upravlja telom."),
    ("science", "zemlja", "Šta je atmosfera?", "Atmosfera je sloj gasova koji obavija Zemlju."),
    ("science", "zemlja", "Šta je klima?", "Klima je dugoročno prosečno stanje vremena na nekom području."),
    ("science", "zemlja", "Koliko je Zemlja stara?", "Zemlja je stara oko 4,5 milijardi godina."),
    ("science", "zemlja", "Koliko procenata Zemljine površine prekriva voda?", "Oko 71% Zemljine površine prekriva voda."),
    ("science", "zemlja", "Koji je najviši sloj Zemljine atmosfere?", "Egzosfera je najviši sloj Zemljine atmosfere."),
    ("science", "zemlja", "Šta je zemljotres?", "Zemljotres je naglo pomeranje Zemljine kore."),
    ("science", "zemlja", "Šta je vulkan?", "Vulkan je otvor u Zemljinoj kori kroz koji izlazi magma."),
    ("science", "zemlja", "Šta je erozija?", "Erozija je proces odnošenja zemljišta vodom, vetrom ili ledom."),
    ("science", "zemlja", "Šta je vodotok?", "Vodotok je prirodni tok vode, kao reka ili potok."),
    # history and technology
    ("history_tech", "istorija", "Koje godine je počeo Prvi svetski rat?", "Prvi svetski rat počeo je 1914. godine."),
    ("history_tech", "istorija", "Koje godine se završio Prvi svetski rat?", "Prvi svetski rat završio se 1918. godine."),
    ("history_tech", "istorija", "Koje godine je počeo Drugi svetski rat?", "Drugi svetski rat počeo je 1939. godine."),
    ("history_tech", "istorija", "Koje godine se završio Drugi svetski rat?", "Drugi svetski rat završio se 1945. godine."),
    ("history_tech", "istorija", "Kada je pao Berlinski zid?", "Berlinski zid pao je 9. novembra 1989. godine."),
    ("history_tech", "istorija", "Koje godine je čovek prvi put stao na Mesec?", "Čovek je prvi put stao na Mesec 1969. godine."),
    ("history_tech", "istorija", "Ko je bio prvi čovek na Mesecu?", "Nil Armstrong je bio prvi čovek na Mesecu."),
    ("history_tech", "istorija", "Koje godine je osnovana Ujedinjena nacija?", "Ujedinjene nacije osnovane su 1945. godine."),
    ("history_tech", "istorija", "Koje godine je potpisana Povelja Ujedinjenih nacija?", "Povelja Ujedinjenih nacija potpisana je 1945. godine u San Francisku."),
    ("history_tech", "istorija", "Koje godine je osnovana Evropska unija?", "Evropska unija osnovana je 1993. godine."),
    ("history_tech", "istorija", "Koje godine je uveden evro kao gotovina?", "Evro je kao gotovina uveden 2002. godine."),
    ("history_tech", "istorija", "Koje godine je pao Rimsko carstvo na zapadu?", "Zapadno Rimsko carstvo palo je 476. godine."),
    ("history_tech", "istorija", "Koje godine je Kolumbo stigao u Ameriku?", "Kolumbo je stigao u Ameriku 1492. godine."),
    ("history_tech", "istorija", "Koje godine je Magelan započeo put oko sveta?", "Magelan je započeo put oko sveta 1519. godine."),
    ("history_tech", "istorija", "Koje godine je počela Francuska revolucija?", "Francuska revolucija počela je 1789. godine."),
    ("history_tech", "istorija", "Koje godine je potpisana Američka deklaracija nezavisnosti?", "Američka deklaracija nezavisnosti potpisana je 1776. godine."),
    ("history_tech", "istorija", "Ko je bio prvi predsednik Sjedinjenih Američkih Država?", "Džordž Vašington je bio prvi predsednik Sjedinjenih Američkih Država."),
    ("history_tech", "istorija", "Koje godine je padao komunizam u Istočnoj Evropi?", "Komunizam u Istočnoj Evropi padao je krajem 1989. godine."),
    ("history_tech", "istorija", "Koji događaj je označio početak Prvog svetskog rata?", "Atentat na nadvojvodu Franca Ferdinanda u Sarajevu 1914. godine označio je početak Prvog svetskog rata."),
    ("history_tech", "istorija", "Koji događaj je označio početak Drugog svetskog rata u Evropi?", "Napad Nemačke na Poljsku 1939. godine označio je početak Drugog svetskog rata u Evropi."),
    ("history_tech", "pronalasci", "Ko je izumeo telefon?", "Aleksandar Grejam Bel je poznat kao izumitelj telefona."),
    ("history_tech", "pronalasci", "Ko je izumeo sijalicu?", "Tomas Edison je poznat po usavršavanju sijalice."),
    ("history_tech", "pronalasci", "Ko je otkrio penicilin?", "Aleksandar Fleming je otkrio penicilin."),
    ("history_tech", "pronalasci", "Ko je otkrio radioaktivnost?", "Anri Bekerel je otkrio radioaktivnost, a Marija Kiri je istraživala radioaktivne elemente."),
    ("history_tech", "pronalasci", "Ko je otkrio polonijum i radijum?", "Marija Kiri je otkrila polonijum i radijum."),
    ("history_tech", "pronalasci", "Ko je izumeo štampariju sa pokretnim slovima u Evropi?", "Johanes Gutenberg je u Evropi uveo štampariju sa pokretnim slovima."),
    ("history_tech", "pronalasci", "Ko je izumeo parnu mašinu?", "Džejms Vat je usavršio parnu mašinu."),
    ("history_tech", "pronalasci", "Ko je izumeo prvi programabilni računar?", "Čarls Bebidž je osmislio prvi programabilni računar."),
    ("history_tech", "pronalasci", "Ko je napisala prvi računarski program?", "Ada Lavlejs je napisala prvi računarski program."),
    ("history_tech", "pronalasci", "Ko je osmislio Tjuringovu mašinu?", "Alan Tjuring je osmislio Tjuringovu mašinu."),
    ("history_tech", "pronalasci", "Ko je izumeo prvi telefon?", "Aleksandar Grejam Bel je izumeo telefon."),
    ("history_tech", "pronalasci", "Ko je izumeo prvi automobil sa benzinskim motorom?", "Karl Benc je izumeo prvi automobil sa benzinskim motorom."),
    ("history_tech", "pronalasci", "Ko je prvi poleteo avionom?", "Braća Rajt su prvi poleteli motornim avionom 1903. godine."),
    ("history_tech", "tehnologija", "Šta je računar?", "Računar je elektronski uređaj koji obrađuje podatke po uputstvima programa."),
    ("history_tech", "tehnologija", "Šta je program?", "Program je skup uputstava koje računar izvršava."),
    ("history_tech", "tehnologija", "Šta je algoritam?", "Algoritam je precizan niz koraka za rešavanje zadatka."),
    ("history_tech", "tehnologija", "Šta je internet?", "Internet je globalna mreža povezanih računara."),
    ("history_tech", "tehnologija", "Šta je vebsajt?", "Vebsajt je skup povezanih stranica dostupnih na internetu."),
    ("history_tech", "tehnologija", "Šta je pretraživač?", "Pretraživač je program ili servis koji pomaže da se pronađu informacije na internetu."),
    ("history_tech", "tehnologija", "Šta je elektronska pošta?", "Elektronska pošta je način slanja poruka preko računarske mreže."),
    ("history_tech", "tehnologija", "Šta je lozinka?", "Lozinka je tajna kombinacija znakova koja štiti nalog."),
    ("history_tech", "tehnologija", "Šta je datoteka?", "Datoteka je skup podataka sačuvan pod određenim imenom."),
    ("history_tech", "tehnologija", "Šta je baza podataka?", "Baza podataka je organizovan skup podataka koji se može pretraživati."),
    ("history_tech", "tehnologija", "Šta je server?", "Server je računar ili program koji pruža usluge drugim računarima."),
    ("history_tech", "tehnologija", "Šta je klijent?", "Klijent je program ili uređaj koji traži uslugu od servera."),
    ("history_tech", "tehnologija", "Šta je mreža?", "Mreža je skup povezanih računara ili uređaja."),
    ("history_tech", "tehnologija", "Šta je bežična mreža?", "Bežična mreža je mreža koja koristi radio talase umesto kablova."),
    ("history_tech", "tehnologija", "Šta je softver?", "Softver je skup programa i podataka koji rade na računaru."),
    ("history_tech", "tehnologija", "Šta je hardver?", "Hardver su fizički delovi računara."),
    ("history_tech", "tehnologija", "Šta je procesor?", "Procesor je deo računara koji izvršava instrukcije programa."),
    ("history_tech", "tehnologija", "Šta je memorija?", "Memorija je deo računara koji čuva podatke i programe."),
    ("history_tech", "tehnologija", "Šta je displej?", "Displej je uređaj koji prikazuje sliku ili tekst."),
    ("history_tech", "tehnologija", "Šta je tastatura?", "Tastatura je uređaj sa tasterima za unos teksta i komandi."),
    ("history_tech", "tehnologija", "Šta je operativni sistem?", "Operativni sistem je program koji upravlja radom računara."),
    ("history_tech", "tehnologija", "Šta je aplikacija?", "Aplikacija je program namenjen za obavljanje određenih zadataka."),
    ("history_tech", "tehnologija", "Šta je veštačka inteligencija?", "Veštačka inteligencija je oblast računarstva koja razvija sisteme sposobne za učenje i rešavanje zadataka."),
    ("history_tech", "tehnologija", "Šta je jezički model?", "Jezički model je računarski model koji predviđa i generiše tekst."),
    ("history_tech", "tehnologija", "Šta je podatak?", "Podatak je pojedinačna činjenica ili vrednost koja se obrađuje."),
    ("history_tech", "tehnologija", "Šta je informacija?", "Informacija je podatak koji ima značenje za primaoca."),
    ("history_tech", "tehnologija", "Šta je komunikacija?", "Komunikacija je razmena informacija između ljudi ili uređaja."),
    ("history_tech", "tehnologija", "Šta je tehnologija?", "Tehnologija je primena naučnih znanja u praktične svrhe."),
    ("history_tech", "internet", "Koje godine je osnovan Google?", "Google je osnovan 4. septembra 1998. godine."),
    ("history_tech", "internet", "Koje godine je osnovan Facebook?", "Facebook je osnovan 4. februara 2004. godine."),
    ("history_tech", "internet", "Koje godine je pokrenuta Wikipedia?", "Wikipedia je pokrenuta 15. januara 2001. godine."),
    ("history_tech", "internet", "Koje godine je osnovan YouTube?", "YouTube je osnovan 14. februara 2005. godine."),
    ("history_tech", "internet", "Kada je YouTube javno pokrenut?", "YouTube je javno pokrenut 15. decembra 2005. godine."),
    ("history_tech", "internet", "Koje godine je Google kupio YouTube?", "Google je kupio YouTube 2006. godine."),
    ("history_tech", "internet", "Koje godine je osnovan Apple?", "Apple je osnovan 1. aprila 1976. godine."),
    ("history_tech", "internet", "Koje godine je osnovan Microsoft?", "Microsoft je osnovan 4. aprila 1975. godine."),
    ("history_tech", "internet", "Koje godine je osnovan Amazon?", "Amazon je osnovan 5. jula 1994. godine."),
    ("history_tech", "internet", "Koje godine je predstavljen prvi iPhone?", "Prvi iPhone predstavljen je 2007. godine."),
    ("history_tech", "internet", "Ko je osnovao Microsoft?", "Bill Gates i Paul Allen osnovali su Microsoft."),
    ("history_tech", "internet", "Ko je osnovao Apple?", "Steve Jobs, Steve Wozniak i Ronald Wayne osnovali su Apple."),
    ("history_tech", "internet", "Ko je osnovao Facebook?", "Mark Zuckerberg osnovao je Facebook."),
    ("history_tech", "internet", "Ko je osnovao Amazon?", "Jeff Bezos osnovao je Amazon."),
    ("history_tech", "internet", "Ko je osnovao Google?", "Larry Page i Sergey Brin osnovali su Google."),
    ("history_tech", "internet", "Šta je HTTP?", "HTTP je protokol koji se koristi za prenos veb stranica."),
    ("history_tech", "internet", "Šta je URL?", "URL je adresa koja pokazuje gde se nalazi veb resurs."),
    ("history_tech", "internet", "Šta je IP adresa?", "IP adresa je broj koji identifikuje uređaj u računarskoj mreži."),
    ("history_tech", "internet", "Šta je DNS?", "DNS je sistem koji prevodi nazive domena u IP adrese."),
    ("history_tech", "internet", "Šta je veb pregledač?", "Veb pregledač je program za prikazivanje veb stranica."),
    ("history_tech", "internet", "Šta je kolačić na internetu?", "Kolačić je mali podatak koji vebsajt čuva u pregledaču."),
    ("history_tech", "internet", "Šta je cloud?", "Cloud je korišćenje računarskih resursa preko interneta."),
    ("history_tech", "internet", "Šta je Wi-Fi?", "Wi-Fi je tehnologija za bežično povezivanje uređaja na mrežu."),
    ("history_tech", "internet", "Šta je Bluetooth?", "Bluetooth je tehnologija za bežično povezivanje uređaja na malim rastojanjima."),
    ("history_tech", "internet", "Šta je sajber bezbednost?", "Sajber bezbednost je zaštita računara, mreža i podataka od napada."),
    ("history_tech", "internet", "Šta je virus u računarstvu?", "Računarski virus je program koji se sam širi i može da ošteti sistem."),
    ("history_tech", "internet", "Šta je enkripcija?", "Enkripcija je postupak kojim se podaci pretvaraju u oblik koji neovlašćeni ne mogu da pročitaju."),
    ("history_tech", "internet", "Šta je backup?", "Backup je rezervna kopija podataka."),
    ("history_tech", "internet", "Šta je otvoreni kod?", "Otvoreni kod je softver čiji je izvorni kod dostupan za pregled i izmenu."),
    ("history_tech", "internet", "Šta je API?", "API je skup pravila koja omogućava programima da komuniciraju."),
    ("history_tech", "internet", "Šta je baza podataka?", "Baza podataka je organizovan skup podataka koji se može pretraživati."),
    ("history_tech", "internet", "Šta je programski jezik?", "Programski jezik je formalni jezik za pisanje programa."),
    ("history_tech", "internet", "Šta je Python?", "Python je programski jezik poznat po čitljivoj sintaksi."),
    ("history_tech", "internet", "Šta je JavaScript?", "JavaScript je programski jezik koji se često koristi za interaktivnost na veb stranicama."),
    ("history_tech", "internet", "Šta je HTML?", "HTML je jezik za strukturiranje sadržaja na veb stranicama."),
    ("history_tech", "internet", "Šta je CSS?", "CSS je jezik za stilizovanje veb stranica."),
    ("history_tech", "internet", "Šta je SQL?", "SQL je jezik za rad sa relacionim bazama podataka."),
    ("history_tech", "internet", "Šta je Git?", "Git je sistem za praćenje izmena u izvornom kodu."),
    ("history_tech", "internet", "Šta je Linux?", "Linux je operativni sistem otvorenog koda."),
    ("history_tech", "internet", "Šta je Windows?", "Windows je operativni sistem kompanije Microsoft."),
    ("history_tech", "internet", "Šta je Android?", "Android je operativni sistem za mobilne uređaje."),
    ("history_tech", "internet", "Šta je iOS?", "iOS je operativni sistem za iPhone uređaje."),
    # Serbia
    ("serbia", "geografija", "Koji je glavni grad Srbije?", "Glavni grad Srbije je Beograd."),
    ("serbia", "geografija", "Koji je najveći grad u Srbiji?", "Najveći grad u Srbiji je Beograd."),
    ("serbia", "geografija", "Koji je glavni grad Vojvodine?", "Glavni grad Vojvodine je Novi Sad."),
    ("serbia", "geografija", "Koji je najveći grad u Vojvodini?", "Najveći grad u Vojvodini je Novi Sad."),
    ("serbia", "geografija", "Na ušću kojih reka se nalazi Beograd?", "Beograd se nalazi na ušću Save u Dunav."),
    ("serbia", "geografija", "Koja reka protiče kroz Beograd?", "Kroz Beograd protiču Sava i Dunav."),
    ("serbia", "geografija", "Koja reka protiče kroz Novi Sad?", "Kroz Novi Sad protiče Dunav."),
    ("serbia", "geografija", "Koja reka protiče kroz Niš?", "Kroz Niš protiče Nišava."),
    ("serbia", "geografija", "Koja reka protiče kroz Kragujevac?", "Kroz Kragujevac protiče Lepenica."),
    ("serbia", "geografija", "Koja reka protiče kroz Užice?", "Kroz Užice protiče Đetinja."),
    ("serbia", "geografija", "Koja reka protiče kroz Valjevo?", "Kroz Valjevo protiče Kolubara."),
    ("serbia", "geografija", "Koja reka protiče kroz Šabac?", "Kroz Šabac protiče Sava."),
    ("serbia", "geografija", "Koja reka protiče kroz Smederevo?", "Kroz Smederevo protiče Dunav."),
    ("serbia", "geografija", "Koja reka protiče kroz Pančevo?", "Kroz Pančevo protiče Tamiš."),
    ("serbia", "geografija", "Koja reka protiče kroz Zrenjanin?", "Kroz Zrenjanin protiče Begej."),
    ("serbia", "geografija", "Koja reka protiče kroz Suboticu?", "Kroz Suboticu ne protiče velika reka, ali u blizini je reka Tisa."),
    ("serbia", "geografija", "Koja je najduža reka u Srbiji?", "Dunav je najduža reka koja protiče kroz Srbiju."),
    ("serbia", "geografija", "Koje jezero se nalazi kod Novog Sada?", "Kod Novog Sada se nalazi Ribarsko ostrvo."),
    ("serbia", "geografija", "Koje jezero se nalazi u Vojvodini i poznato je po pticama?", "Ludoško jezero se nalazi u Vojvodini i poznato je po pticama."),
    ("serbia", "geografija", "Koje jezero se nalazi na Dunavu kod Kladova?", "Đerdapsko jezero se nalazi na Dunavu kod Kladova."),
    ("serbia", "geografija", "Koja planina se nalazi u zapadnoj Srbiji i poznata je po zimskom turizmu?", "Zlatibor se nalazi u zapadnoj Srbiji i poznat je po zimskom turizmu."),
    ("serbia", "geografija", "Koja planina se nalazi u centralnoj Srbiji i poznata je po skijanju?", "Kopaonik se nalazi u centralnoj Srbiji i poznat je po skijanju."),
    ("serbia", "geografija", "Koja planina se nalazi u istočnoj Srbiji?", "Stara Planina se nalazi u istočnoj Srbiji."),
    ("serbia", "geografija", "Koja planina se nalazi u Vojvodini?", "Fruška gora se nalazi u Vojvodini."),
    ("serbia", "geografija", "Koji nacionalni park je najstariji u Srbiji?", "Nacionalni park Fruška gora je najstariji nacionalni park u Srbiji."),
    ("serbia", "geografija", "Koji nacionalni park se nalazi na istoku Srbije?", "Nacionalni park Đerdap se nalazi na istoku Srbije."),
    ("serbia", "geografija", "Koji nacionalni park se nalazi na jugozapadu Srbije?", "Nacionalni park Tara se nalazi na jugozapadu Srbije."),
    ("serbia", "geografija", "Koji nacionalni park se nalazi u centralnoj Srbiji?", "Nacionalni park Kopaonik se nalazi u centralnoj Srbiji."),
    ("serbia", "geografija", "Koji grad je poznat kao grad na Dunavu i dom EXIT festivala?", "Novi Sad je poznat kao grad na Dunavu i dom EXIT festivala."),
    ("serbia", "geografija", "U kom gradu se održava EXIT festival?", "EXIT festival se održava u Novom Sadu."),
    ("serbia", "geografija", "Koji grad je poznat po Ćele kuli?", "Niš je poznat po Ćele kuli."),
    ("serbia", "geografija", "Koji grad je poznat po filmskom festivalu FEST?", "Beograd je poznat po filmskom festivalu FEST."),
    ("serbia", "geografija", "Koji grad je sedište Autonomne Pokrajine Vojvodine?", "Novi Sad je sedište Autonomne Pokrajine Vojvodine."),
    ("serbia", "geografija", "Koji grad je poznat po mostu na Drini?", "Višegrad je poznat po mostu na Drini."),
    ("serbia", "geografija", "Koji grad se nalazi na ušću Tise u Dunav?", "Titel se nalazi na ušću Tise u Dunav."),
    ("serbia", "geografija", "Koji grad je poznat po vinskim podrumima u Vojvodini?", "Sremski Karlovci su poznati po vinskim podrumima."),
    ("serbia", "geografija", "Koje je najveće ostrvo u Srbiji?", "Najveće rečno ostrvo u Srbiji je Ada Ciganlija."),
    ("serbia", "geografija", "Šta je Ada Ciganlija?", "Ada Ciganlija je rečno ostrvo i popularno kupalište u Beogradu."),
    ("serbia", "istorija", "Koje godine je osnovana srednjovekovna srpska država Raška?", "Raška je nastala u ranom srednjem veku, u 7. i 8. veku."),
    ("serbia", "istorija", "Ko je bio Stefan Nemanja?", "Stefan Nemanja je bio srpski veliki župan i osnivač dinastije Nemanjića."),
    ("serbia", "istorija", "Ko je bio Sveti Sava?", "Sveti Sava je bio srpski arhiepiskop i prosvetitelj, sin Stefana Nemanje."),
    ("serbia", "istorija", "Koje godine je Kosovo postalo deo srpske države?", "Kosovo je u srednjem veku bilo deo srpske države, posebno u vreme Nemanjića."),
    ("serbia", "istorija", "Koje godine je bila Kosovska bitka?", "Kosovska bitka bila je 1389. godine."),
    ("serbia", "istorija", "Ko je bio knez Lazar?", "Knez Lazar je bio srpski vladar koji je predvodio srpsku vojsku u Kosovskoj bici."),
    ("serbia", "istorija", "Koje godine je Srbija dobila nezavisnost od Osmanskog carstva?", "Srbija je dobila nezavisnost 1878. godine."),
    ("serbia", "istorija", "Koje godine je proglašena Kraljevina Srbija?", "Kraljevina Srbija proglašena je 1882. godine."),
    ("serbia", "istorija", "Koji događaj je označio početak Prvog svetskog rata u Sarajevu?", "Atentat na nadvojvodu Franca Ferdinanda 28. juna 1914. godine u Sarajevu označio je početak Prvog svetskog rata."),
    ("serbia", "istorija", "Koje godine je osnovana Kraljevina Srba, Hrvata i Slovenaca?", "Kraljevina Srba, Hrvata i Slovenaca osnovana je 1918. godine."),
    ("serbia", "istorija", "Koje godine je Kraljevina Jugoslavija promenila ime?", "Kraljevina Jugoslavija promenila je ime 1929. godine."),
    ("serbia", "istorija", "Koje godine je osnovana Socijalistička Federativna Republika Jugoslavija?", "SFR Jugoslavija osnovana je 1945. godine."),
    ("serbia", "istorija", "Koje godine se raspala SFR Jugoslavija?", "SFR Jugoslavija se raspala početkom 1990-ih godina."),
    ("serbia", "istorija", "Koje godine je Srbija i Crna Gora promenila ime u Srbija?", "Srbija je 2006. godine postala samostalna država."),
    ("serbia", "istorija", "Koje godine je Srbija postala članica Ujedinjenih nacija?", "Srbija je postala članica Ujedinjenih nacija 2000. godine."),
    ("serbia", "istorija", "Koje godine je Srbija podnela zahtev za članstvo u Evropskoj uniji?", "Srbija je podnela zahtev za članstvo u Evropskoj uniji 2009. godine."),
    ("serbia", "istorija", "Koje godine je Srbija dobila status kandidata za Evropsku uniju?", "Srbija je dobila status kandidata za Evropsku uniju 2012. godine."),
    ("serbia", "istorija", "Koje godine je potpisan Dejtonski sporazum?", "Dejtonski sporazum potpisan je 1995. godine."),
    ("serbia", "kultura", "Koja je najpoznatija srpska slava?", "Slava je porodični praznik u Srbiji, a najpoznatija je krsna slava."),
    ("serbia", "kultura", "Šta je slava?", "Slava je srpski pravoslavni običaj proslave porodičnog sveca."),
    ("serbia", "kultura", "Šta je Vidovdan?", "Vidovdan je srpski pravoslavni praznik i dan sećanja na Kosovsku bitku."),
    ("serbia", "kultura", "Šta je Sveti Sava?", "Sveti Sava je srpski pravoslavni svetitelj i zaštitnik škola."),
    ("serbia", "kultura", "Koji je nacionalni simbol Srbije?", "Grb, zastava i himna su nacionalni simboli Srbije."),
    ("serbia", "kultura", "Kako se zove himna Srbije?", "Himna Srbije zove se Bože pravde."),
    ("serbia", "kultura", "Koje su boje srpske zastave?", "Srpska zastava ima crvenu, plavu i belu boju."),
    ("serbia", "kultura", "Šta je kolo?", "Kolo je tradicionalni srpski narodni ples."),
    ("serbia", "kultura", "Šta je gusle?", "Gusle su tradicionalni srpski žičani instrument."),
    ("serbia", "kultura", "Šta je frula?", "Frula je tradicionalni srpski duvački instrument."),
    ("serbia", "kultura", "Šta je šajkača?", "Šajkača je tradicionalna srpska kapa."),
    ("serbia", "kultura", "Šta je opanak?", "Opanak je tradicionalna srpska kožna obuća."),
    ("serbia", "kultura", "Šta je ćilim?", "Ćilim je tradicionalni srpski tkani tepih."),
    ("serbia", "kultura", "Šta je slava?", "Slava je porodični praznik posvećen zaštitniku doma."),
    ("serbia", "kultura", "Koji je najveći verski praznik u Srbiji?", "Uskrs je najveći hrišćanski praznik, a Božić je jedan od najvažnijih."),
    ("serbia", "kultura", "Kada se proslavlja Božić u Srbiji?", "Božić se u Srbiji proslavlja 7. januara po julijanskom kalendaru."),
    ("serbia", "kultura", "Kada se proslavlja Nova godina u Srbiji?", "Nova godina se proslavlja 1. januara, a srpska pravoslavna Nova godina 14. januara."),
    ("serbia", "kultura", "Šta je Badnji dan?", "Badnji dan je dan uoči Božića."),
    ("serbia", "kultura", "Šta je Uskrs?", "Uskrs je hrišćanski praznik vaskrsenja Isusa Hrista."),
    ("serbia", "kultura", "Šta je krsna slava?", "Krsna slava je porodični praznik koji se nasleđuje sa kolena na koleno."),
    ("serbia", "kultura", "Šta je srpska kuhinja?", "Srpska kuhinja obuhvata jela od mesa, povrća, testa i mlečnih proizvoda."),
    ("serbia", "kultura", "Koje je najpoznatije srpsko jelo?", "Ćevapi i pljeskavica su među najpoznatijim srpskim jelima."),
    ("serbia", "kultura", "Šta je ajvar?", "Ajvar je namaz od pečene paprike i patlidžana."),
    ("serbia", "kultura", "Šta je kajmak?", "Kajmak je mlečni proizvod kremaste teksture."),
    ("serbia", "kultura", "Šta je sarma?", "Sarma je jelo od kiselog kupusa punjenog mlevenim mesom i pirinčem."),
    ("serbia", "kultura", "Šta je gibanica?", "Gibanica je tradicionalni kolač od testa, sira i jaja."),
    ("serbia", "kultura", "Šta je proja?", "Proja je kukuruzni hleb."),
    ("serbia", "kultura", "Šta je prebranac?", "Prebranac je jelo od pasulja i luka."),
    ("serbia", "kultura", "Šta je karađorđeva šnicla?", "Karađorđeva šnicla je pohovan rolovan svinjski file punjen kajmakom."),
    ("serbia", "kultura", "Šta je tulumba?", "Tulumba je prženi kolač u sirupu."),
    ("serbia", "kultura", "Šta je vanilica?", "Vanilica je mali kolačić sa džemom."),
    ("serbia", "kultura", "Šta je žito?", "Žito je slatko jelo od pšenice, oraha i šećera koje se pravi za slavu."),
    # everyday
    ("everyday", "zdravlje", "Koliko sati sna je potrebno odrasloj osobi?", "Odrasloj osobi je obično potrebno 7 do 9 sati sna."),
    ("everyday", "zdravlje", "Koliko vode treba piti dnevno?", "Preporučuje se oko 1,5 do 2 litre vode dnevno, zavisno od potreba."),
    ("everyday", "zdravlje", "Koliko često treba prati ruke?", "Ruke treba prati pre jela, posle toaleta i posle boravka napolju."),
    ("everyday", "zdravlje", "Šta treba raditi kada kijamo ili kašljemo?", "Treba kijati u maramicu ili u pregib lakta."),
    ("everyday", "zdravlje", "Koliko puta dnevno treba prati zube?", "Zube treba prati najmanje dva puta dnevno."),
    ("everyday", "zdravlje", "Koliko dugo treba prati zube?", "Zube treba prati oko dva minuta."),
    ("everyday", "zdravlje", "Šta je zdrava ishrana?", "Zdrava ishrana je raznovrsna i bogata voćem, povrćem, proteinima i vlaknima."),
    ("everyday", "zdravlje", "Koliko obroka dnevno je uobičajeno?", "Uobičajeno je tri glavna obroka i jedna do dve užine."),
    ("everyday", "zdravlje", "Zašto je doručak važan?", "Doručak daje energiju za početak dana i pomaže u održavanju koncentracije."),
    ("everyday", "zdravlje", "Šta treba raditi kod blagog opekotina?", "Blagu opekotinu treba hladiti mlakom vodom i pokriti čistim zavojem."),
    ("everyday", "zdravlje", "Kada treba pozvati lekara?", "Lekara treba pozvati kada simptomi ne prolaze, pogoršavaju se ili su ozbiljni."),
    ("everyday", "zdravlje", "Kolika je normalna telesna temperatura?", "Normalna telesna temperatura je oko 36,5 do 37 °C."),
    ("everyday", "zdravlje", "Šta je groznica?", "Groznica je povišena telesna temperatura, često znak infekcije."),
    ("everyday", "zdravlje", "Zašto je vežbanje važno?", "Vežbanje jača telo, poboljšava raspoloženje i smanjuje rizik od bolesti."),
    ("everyday", "zdravlje", "Koliko često treba da se krećemo?", "Odraslima se preporučuje najmanje 150 minuta umerene fizičke aktivnosti nedeljno."),
    ("everyday", "zdravlje", "Šta je dehidratacija?", "Dehidratacija je gubitak previše vode iz organizma."),
    ("everyday", "zdravlje", "Koji su znaci dehidratacije?", "Znaci dehidratacije su žeđ, suva usta, tamna mokraća i umor."),
    ("everyday", "zdravlje", "Šta je alergija?", "Alergija je preterana reakcija imunog sistema na neku supstancu."),
    ("everyday", "zdravlje", "Šta je prehlada?", "Prehlada je blaga virusna infekcija gornjih disajnih puteva."),
    ("everyday", "zdravlje", "Šta je grip?", "Grip je virusna infekcija koja često izaziva visoku temperaturu, bolove i umor."),
    ("everyday", "zdravlje", "Šta je vakcina?", "Vakcina je sredstvo koje pomaže imunom sistemu da prepozna i savlada uzročnika bolesti."),
    ("everyday", "zdravlje", "Zašto je higijena važna?", "Higijena pomaže u sprečavanju širenja infekcija."),
    ("everyday", "zdravlje", "Šta je prva pomoć?", "Prva pomoć je skup postupaka kojima se pomaže povređenom ili bolesnom do dolaska lekara."),
    ("everyday", "zdravlje", "Koji je broj hitne pomoći u Srbiji?", "Broj hitne pomoći u Srbiji je 194."),
    ("everyday", "zdravlje", "Koji je opšti broj za hitne situacije u Evropi?", "Opšti broj za hitne situacije u Evropi je 112."),
    ("everyday", "zdravlje", "Koji je broj policije u Srbiji?", "Broj policije u Srbiji je 192."),
    ("everyday", "zdravlje", "Koji je broj vatrogasaca u Srbiji?", "Broj vatrogasaca u Srbiji je 193."),
    ("everyday", "hrana", "Kako se kuvaju jaja?", "Jaja se kuvaju u ključaloj vodi oko 6 do 10 minuta, zavisno od željene tvrdoće."),
    ("everyday", "hrana", "Koliko dugo se kuvaju tvrdo kuvana jaja?", "Tvrdo kuvana jaja kuvaju se oko 10 minuta."),
    ("everyday", "hrana", "Koliko dugo se kuvaju meko kuvana jaja?", "Meko kuvana jaja kuvaju se oko 4 do 6 minuta."),
    ("everyday", "hrana", "Kako se čuva hleb da ostane svež?", "Hleb treba čuvati u zatvorenoj kesi ili kutiji na sobnoj temperaturi."),
    ("everyday", "hrana", "Gde treba čuvati mleko?", "Mleko treba čuvati u frižideru."),
    ("everyday", "hrana", "Gde treba čuvati meso?", "Meso treba čuvati u frižideru ili zamrzivaču."),
    ("everyday", "hrana", "Kako se zna da je hrana pokvarena?", "Pokvarena hrana često ima neprijatan miris, promenjenu boju ili teksturu."),
    ("everyday", "hrana", "Šta je hladni lanac?", "Hladni lanac je održavanje hrane na niskoj temperaturi od proizvodnje do potrošnje."),
    ("everyday", "hrana", "Koliko šolja vode je potrebno za jednu šolju pirinča?", "Za jednu šolju pirinča obično je potrebno oko dve šolje vode."),
    ("everyday", "hrana", "Kako se kuva testenina?", "Testenina se kuva u ključaloj posoljenoj vodi dok ne omekša."),
    ("everyday", "hrana", "Šta je piramida ishrane?", "Piramida ishrane je slikovni prikaz preporučenih grupa namirnica."),
    ("everyday", "hrana", "Koje su osnovne grupe namirnica?", "Osnovne grupe namirnica su žitarice, voće, povrće, proteini i mlečni proizvodi."),
    ("everyday", "hrana", "Zašto treba prati voće i povrće?", "Voće i povrće treba prati da bi se uklonile prljavština i eventualni ostaci pesticida."),
    ("everyday", "hrana", "Šta je zamrzavanje hrane?", "Zamrzavanje je način čuvanja hrane na niskim temperaturama."),
    ("everyday", "hrana", "Koliko dugo se hrana može čuvati u zamrzivaču?", "Zavisno od namirnice, od nekoliko nedelja do nekoliko meseci."),
    ("everyday", "hrana", "Šta je pasterizacija?", "Pasterizacija je zagrevanje hrane radi uništavanja štetnih mikroorganizama."),
    ("everyday", "hrana", "Zašto je doručak važan?", "Doručak obezbeđuje energiju i hranljive materije za početak dana."),
    ("everyday", "hrana", "Šta treba piti uz obrok?", "Uz obrok je najbolje piti vodu."),
    ("everyday", "hrana", "Koliko šećera treba unositi dnevno?", "Preporučuje se ograničiti dodati šećer što je više moguće."),
    ("everyday", "hrana", "Šta je vegetarijanska ishrana?", "Vegetarijanska ishrana ne uključuje meso, ali može uključivati mlečne proizvode i jaja."),
    ("everyday", "sigurnost", "Šta treba uraditi ako izbije požar u kući?", "Treba odmah izaći iz kuće, pozvati vatrogasce na 193 i ne vraćati se unutra."),
    ("everyday", "sigurnost", "Šta treba uraditi ako osetite miris gasa?", "Treba zatvoriti ventil, otvoriti prozore, ne uključivati struju i izaći napolje."),
    ("everyday", "sigurnost", "Šta treba uraditi tokom zemljotresa?", "Treba se skloniti pod čvrst sto, zaštititi glavu i sačekati da prođe."),
    ("everyday", "sigurnost", "Šta treba uraditi ako se izgubite u gradu?", "Treba potražiti pomoć u prodavnici ili policiji i imati broj telefona bliskih osoba."),
    ("everyday", "sigurnost", "Zašto ne treba deliti lekove?", "Lekove ne treba deliti jer su propisani za određenu osobu i stanje."),
    ("everyday", "sigurnost", "Šta treba uraditi ako neko izgubi svest?", "Treba pozvati hitnu pomoć na 194 i proveriti da li diše."),
    ("everyday", "sigurnost", "Šta treba uraditi kod jakog krvarenja?", "Treba pritisnuti ranu čistom krpom i pozvati hitnu pomoć."),
    ("everyday", "sigurnost", "Zašto treba vezati pojas u automobilu?", "Pojas smanjuje rizik od teških povreda u saobraćajnoj nesreći."),
    ("everyday", "sigurnost", "Šta treba uraditi pre nego što uključite električni uređaj?", "Treba proveriti da li je uređaj ispravan i da li su ruke suve."),
    ("everyday", "sigurnost", "Zašto ne treba preopteretiti strujno kolo?", "Preopterećenje može izazvati požar ili oštećenje instalacije."),
    ("everyday", "sigurnost", "Šta treba uraditi ako vas ugrize pas?", "Ranu treba oprati sapunom i vodom i potražiti lekarsku pomoć."),
    ("everyday", "sigurnost", "Šta treba uraditi kod ujeda insekta?", "Mesto ujeda treba ohladiti i izbegavati češanje; kod jakih reakcija pozvati lekara."),
    ("everyday", "sigurnost", "Zašto treba proveriti dimnjak pre grejne sezone?", "Provera dimnjaka sprečava trovanje ugljen-monoksidom i požar."),
    ("everyday", "sigurnost", "Šta je ugljen-monoksid?", "Ugljen-monoksid je otrovan gas bez boje i mirisa koji nastaje nepotpunim sagorevanjem."),
    ("everyday", "sigurnost", "Zašto treba imati detektor dima?", "Detektor dima rano upozorava na požar i može spasiti život."),
    ("everyday", "sigurnost", "Šta treba uraditi ako se zaglavite u liftu?", "Treba ostati miran, pritisnuti dugme za alarm i sačekati pomoć."),
    ("everyday", "sigurnost", "Šta treba uraditi ako izgubite dokumente?", "Treba prijaviti gubitak policiji i izdati nove dokumente."),
    ("everyday", "sigurnost", "Zašto ne treba objavljivati lične podatke online?", "Lični podaci mogu biti zloupotrebljeni za prevaru ili krađu identiteta."),
    ("everyday", "sigurnost", "Šta je phishing?", "Phishing je prevara kojom se lažnim porukama pokušava dobiti poverljive informacije."),
    ("everyday", "sigurnost", "Kako prepoznati lažnu poruku?", "Lažna poruka često traži hitnu akciju, ima čudne linkove ili pravopisne greške."),
    ("everyday", "prakticno", "Kako se pere bela odeća?", "Bela odeća se pere odvojeno, na odgovarajućoj temperaturi i sa belim deterdžentom."),
    ("everyday", "prakticno", "Kako se uklanja mrlja od kafe?", "Mrlju od kafe treba odmah isprati hladnom vodom i blago utrljati deterdžent."),
    ("everyday", "prakticno", "Kako se čisti srebro?", "Srebro se može očistiti mekom krpom i blagim sredstvom za poliranje."),
    ("everyday", "prakticno", "Kako se čuva hleb?", "Hleb treba čuvati u zatvorenoj posudi na sobnoj temperaturi."),
    ("everyday", "prakticno", "Kako se briše prašina?", "Prašina se briše vlažnom krpom ili krpom od mikrovlakana."),
    ("everyday", "prakticno", "Kako se čisti kupaonica?", "Kupaonica se čisti sredstvom za sanitarije i ispira vodom."),
    ("everyday", "prakticno", "Kako se odmače sudovi?", "Sudovi se peru toplom vodom i deterdžentom, a zatim ispiraju."),
    ("everyday", "prakticno", "Kako se pegla košulja?", "Košulja se pegla na odgovarajućoj temperaturi, počevši od kragne i rukava."),
    ("everyday", "prakticno", "Kako se čuva hrana u frižideru?", "Hranu treba čuvati u zatvorenim posudama i odvojeno sirovo meso od gotove hrane."),
    ("everyday", "prakticno", "Kako se štedi struja?", "Struja se štedi gašenjem svetla, korišćenjem štedljivih uređaja i boljom izolacijom."),
    ("everyday", "prakticno", "Kako se štedi voda?", "Voda se štedi zatvaranjem česme dok peremo zube i popravljanjem slavina koje kaplju."),
    ("everyday", "prakticno", "Kako se reciklira papir?", "Papir se odvaja od ostalog otpada i odlaže u posudu za reciklažu."),
    ("everyday", "prakticno", "Kako se reciklira plastika?", "Plastika se pere, sabija i odvaja po vrstama u odgovarajuće kontejnere."),
    ("everyday", "prakticno", "Kako se reciklira staklo?", "Staklo se odvaja po boji i odlaže u kontejnere za staklo."),
    ("everyday", "prakticno", "Šta treba uraditi pre putovanja?", "Pre putovanja treba proveriti dokumente, kartu, smeštaj i vreme polaska."),
    ("everyday", "prakticno", "Kako se priprema torba za put?", "U torbu treba staviti dokumenta, lekove, punjač, odeću i osnovne potrepštine."),
    ("everyday", "prakticno", "Kako se čuva novac na putovanju?", "Novac treba čuvati na više mesta i ne nositi sve u jednoj torbi."),
    ("everyday", "prakticno", "Kako se traži pomoć u stranoj zemlji?", "Pomoć se može tražiti u ambasadi, policiji ili turističkom informativnom centru."),
    ("everyday", "prakticno", "Kako se piše formalni mejl?", "Formalni mejl treba da ima jasan naslov, pozdrav, kratak sadržaj i potpis."),
    ("everyday", "prakticno", "Kako se piše molba?", "Molba treba da sadrži podatke podnosioca, jasan zahtev i obrazloženje."),
    ("everyday", "prakticno", "Kako se priprema za intervju za posao?", "Treba istražiti firmu, pripremiti odgovore o iskustvu i pitanja za poslodavca."),
    ("everyday", "prakticno", "Kako se pravi dobar raspored učenja?", "Dobar raspored uključuje kratke blokove učenja, pauze i ponavljanje gradiva."),
    ("everyday", "prakticno", "Kako se lakše pamti gradivo?", "Gradivo se lakše pamti ako se ponavlja u intervalima i povezuje sa primerima."),
    ("everyday", "prakticno", "Kako se nosi sa stresom?", "Stres se smanjuje dubokim disanjem, šetnjom, odmorom i razgovorom sa bliskom osobom."),
    ("everyday", "prakticno", "Koliko treba da traje pauza od ekrana?", "Preporučuje se kratka pauza od ekrana svakih 20 do 30 minuta."),
    ("everyday", "prakticno", "Kako se pravilno sedi za računarom?", "Treba sedeti uspravno, sa stopalima na podu i ekranom u visini očiju."),
    ("everyday", "prakticno", "Kako se čuva leđa pri podizanju tereta?", "Teret treba podizati savijenim kolenima i pravim leđima, ne izvijajući kičmu."),
    ("everyday", "prakticno", "Kako se pere voće?", "Voće treba oprati pod mlazom vode pre jela."),
    ("everyday", "prakticno", "Kako se čuva hrana u zamrzivaču?", "Hranu treba zamrznuti u zatvorenim posudama i označiti datum."),
    ("everyday", "prakticno", "Kako se čisti pećnica?", "Pećnica se čisti sredstvom za uklanjanje masnoće i ispira vodom."),
    ("everyday", "prakticno", "Kako se čisti frižider?", "Frižider se čisti blagim sredstvom, a zatim obriše čistom krpom."),
    ("everyday", "prakticno", "Kako se čuva nameštaj od drveta?", "Drveni nameštaj treba čistiti mekom krpom i povremeno premazati zaštitnim sredstvom."),
    ("everyday", "prakticno", "Kako se čuva kožna obuća?", "Kožnu obuću treba čistiti mekom četkom i premazati kremom za kožu."),
    ("everyday", "sport", "Koliko igrača ima fudbalski tim?", "Fudbalski tim ima 11 igrača na terenu."),
    ("everyday", "sport", "Koliko igrača ima košarkaški tim?", "Košarkaški tim ima 5 igrača na terenu."),
    ("everyday", "sport", "Koliko igrača ima odbojkaški tim?", "Odbojkaški tim ima 6 igrača na terenu."),
    ("everyday", "sport", "Koliko igrača ima rukometni tim?", "Rukometni tim ima 7 igrača na terenu."),
    ("everyday", "sport", "Koliko igrača ima teniski meč?", "U tenisu igraju jedan na jedan ili dva na dva."),
    ("everyday", "sport", "Koliko traje fudbalski meč?", "Fudbalski meč traje 90 minuta plus sudijska nadoknada."),
    ("everyday", "sport", "Koliko traje košarkaški meč?", "Košarkaški meč traje četiri četvrtine po 10 ili 12 minuta, zavisno od lige."),
    ("everyday", "sport", "Koliko traje odbojkaški set?", "Odbojkaški set se igra do 25 poena, a odlučujući do 15."),
    ("everyday", "sport", "Koliko traje teniski set?", "Teniski set se igra do 6 gemova, uz prednost od dva gema."),
    ("everyday", "sport", "Šta je olimpijska medalja?", "Olimpijska medalja je nagrada za najbolje takmičare na Olimpijskim igrama."),
    ("everyday", "sport", "Koliko često se održavaju Olimpijske igre?", "Olimpijske igre se održavaju svake četiri godine."),
    ("everyday", "sport", "Koji je najpopularniji sport na svetu?", "Fudbal je najpopularniji sport na svetu."),
    ("everyday", "sport", "Koji sport se igra sa loptom i košem?", "Košarka se igra sa loptom i košem."),
    ("everyday", "sport", "Koji sport se igra reketom i lopticom preko mreže?", "Tenis se igra reketom i lopticom preko mreže."),
    ("everyday", "sport", "Šta je maraton?", "Maraton je trka na 42,195 kilometara."),
    ("everyday", "sport", "Koliko je dugačko olimpijsko plivanje?", "Olimpijsko plivanje se održava u bazenu dužine 50 metara."),
    ("everyday", "sport", "Šta je šah?", "Šah je društvena igra na tabli sa 64 polja."),
    ("everyday", "sport", "Koliko figura ima svaki igrač u šahu?", "Svaki igrač u šahu ima 16 figura."),
    ("everyday", "sport", "Šta je gol?", "Gol je poen u fudbalu, hokeju i rukometu."),
    ("everyday", "sport", "Šta je aut?", "Aut je prekid igre kada lopta izađe van terena."),
    ("everyday", "putovanja", "Šta je pasoš?", "Pasoš je javna isprava koja dokazuje identitet i državljanstvo u inostranstvu."),
    ("everyday", "putovanja", "Šta je viza?", "Viza je dozvola za ulazak u stranu državu."),
    ("everyday", "putovanja", "Šta treba poneti na put?", "Na put treba poneti dokumenta, novac, lekove, punjač i odeću."),
    ("everyday", "putovanja", "Kako se proverava vreme leta?", "Vreme leta se proverava na zvaničnoj stranici avio-kompanije ili aerodroma."),
    ("everyday", "putovanja", "Koliko rano treba doći na aerodrom?", "Na međunarodni let treba doći oko dva do tri sata ranije."),
    ("everyday", "putovanja", "Šta je carina?", "Carina je služba koja kontroliše robu koja prelazi granicu."),
    ("everyday", "putovanja", "Šta je osiguranje putovanja?", "Osiguranje putovanja pokriva troškove lečenja i drugih problema tokom puta."),
    ("everyday", "putovanja", "Kako se zove mesto gde avioni polijeću i sleću?", "Aerodrom je mesto gde avioni polijeću i sleću."),
    ("everyday", "putovanja", "Kako se zove mesto gde vozovi staju?", "Železnička stanica je mesto gde vozovi staju."),
    ("everyday", "putovanja", "Kako se zove mesto gde autobusi staju?", "Autobuska stanica je mesto gde autobusi staju."),
    ("everyday", "putovanja", "Šta je red vožnje?", "Red vožnje je raspored polazaka i dolazaka prevoznih sredstava."),
    ("everyday", "putovanja", "Šta je karta za prevoz?", "Karta za prevoz je dokument koji dokazuje pravo na putovanje."),
    ("everyday", "putovanja", "Šta je povratna karta?", "Povratna karta važi za putovanje tamo i nazad."),
    ("everyday", "putovanja", "Šta je jednosmerna karta?", "Jednosmerna karta važi samo za putovanje u jednom smeru."),
    ("everyday", "putovanja", "Šta je turistička agencija?", "Turistička agencija organizuje putovanja i prodaje turističke usluge."),
    ("everyday", "putovanja", "Šta je hostel?", "Hostel je jeftiniji smeštaj, često sa zajedničkim sobama."),
    ("everyday", "putovanja", "Šta je hotel?", "Hotel je smeštajni objekat koji izdaje sobe putnicima."),
    ("everyday", "putovanja", "Šta je recept?", "Recept je lekarsko uputstvo za izdavanje i upotrebu leka."),
    ("everyday", "putovanja", "Šta je mapa?", "Mapa je slikovni prikaz prostora sa putevima i mestima."),
    ("everyday", "putovanja", "Šta je kompas?", "Kompas je uređaj koji pokazuje pravac severa."),
    ("everyday", "putovanja", "Šta je vremenska prognoza?", "Vremenska prognoza je predviđanje vremena za naredne dane."),
    ("everyday", "vreme", "Koliko godišnjih doba ima?", "Godina ima četiri godišnja doba: proleće, leto, jesen i zimu."),
    ("everyday", "vreme", "Koje je najtoplije godišnje doba?", "Leto je najtoplije godišnje doba."),
    ("everyday", "vreme", "Koje je najhladnije godišnje doba?", "Zima je najhladnije godišnje doba."),
    ("everyday", "vreme", "Kada počinje proleće?", "Proleće počinje u martu."),
    ("everyday", "vreme", "Kada počinje leto?", "Leto počinje u junu."),
    ("everyday", "vreme", "Kada počinje jesen?", "Jesen počinje u septembru."),
    ("everyday", "vreme", "Kada počinje zima?", "Zima počinje u decembru."),
    ("everyday", "vreme", "Šta je kiša?", "Kiša je padavina u obliku kapi vode."),
    ("everyday", "vreme", "Šta je sneg?", "Sneg je padavina u obliku ledenih kristala."),
    ("everyday", "vreme", "Šta je vetar?", "Vetar je kretanje vazduha."),
    ("everyday", "vreme", "Šta je oluja?", "Oluja je jako nevreme praćeno vetrom, kišom i često grmljavinom."),
    ("everyday", "vreme", "Šta je munja?", "Munja je električno pražnjenje u atmosferi."),
    ("everyday", "vreme", "Šta je grom?", "Grom je zvučni efekat munje."),
    ("everyday", "vreme", "Šta je duga?", "Duga je optička pojava u obliku obojenog luka na nebu."),
    ("everyday", "vreme", "Šta je magla?", "Magla je oblak koji se nalazi pri zemlji i smanjuje vidljivost."),
    ("everyday", "vreme", "Šta je mraz?", "Mraz je tanki sloj leda koji nastaje hlađenjem površine."),
    ("everyday", "vreme", "Šta je rosa?", "Rosa su sitne kapljice vode koje se ujutru pojavljuju na biljkama."),
    ("everyday", "vreme", "Koliko stepeni ima ledište vode?", "Ledište vode je 0 °C."),
    ("everyday", "vreme", "Koliko stepeni ima ključanje vode?", "Ključanje vode je 100 °C na nivou mora."),
    ("everyday", "vreme", "Kako se meri temperatura?", "Temperatura se meri termometrom."),
    ("everyday", "vreme", "Šta je vlažnost vazduha?", "Vlažnost vazduha je količina vodene pare u vazduhu."),
    ("everyday", "vreme", "Šta je atmosferski pritisak?", "Atmosferski pritisak je sila kojom vazduh deluje na površinu."),
    ("everyday", "vreme", "Šta je klimatska promena?", "Klimatska promena je dugoročna promena temperature i vremenskih obrazaca."),
    ("everyday", "vreme", "Šta je globalno zagrevanje?", "Globalno zagrevanje je rast prosečne temperature na Zemlji."),
    ("everyday", "vreme", "Šta je efekat staklene bašte?", "Efekat staklene bašte je zadržavanje toplote u atmosferi gasovima koji propuštaju sunčevu svetlost."),
    ("everyday", "vreme", "Šta je obnovljiva energija?", "Obnovljiva energija dolazi iz izvora koji se prirodno obnavljaju, kao sunce i vetar."),
    ("everyday", "vreme", "Šta je solarna energija?", "Solarna energija je energija dobijena od sunčevog zračenja."),
    ("everyday", "vreme", "Šta je vetroelektrana?", "Vetroelektrana je postrojenje koje proizvodi struju pomoću vetra."),
    ("everyday", "vreme", "Šta je hidroelektrana?", "Hidroelektrana je postrojenje koje proizvodi struju pomoću vode."),
    ("everyday", "vreme", "Šta je reciklaža?", "Reciklaža je ponovna upotreba materijala za proizvodnju novih proizvoda."),
    ("everyday", "vreme", "Zašto je reciklaža važna?", "Reciklaža smanjuje otpad i štedi prirodne resurse."),
    ("everyday", "vreme", "Šta je zagađenje?", "Zagađenje je unošenje štetnih materija u vazduh, vodu ili zemlju."),
    ("everyday", "vreme", "Kako se smanjuje zagađenje vazduha?", "Zagađenje vazduha se smanjuje korišćenjem javnog prevoza, bicikla i čiste energije."),
    ("everyday", "vreme", "Šta je otpad?", "Otpad je materijal koji više ne koristimo i koji treba pravilno odložiti."),
    ("everyday", "vreme", "Šta je kompost?", "Kompost je organski materijal koji nastaje razlaganjem biljnog otpada."),
    ("everyday", "vreme", "Šta je štedna sijalica?", "Štedna sijalica je sijalica koja troši manje struje od obične."),
    ("everyday", "vreme", "Zašto treba gasiti svetlo kada izlazimo?", "Gašenjem svetla štedimo struju i smanjujemo troškove."),
    ("everyday", "vreme", "Šta je izolacija kuće?", "Izolacija kuće je sloj materijala koji smanjuje gubitak toplote."),
    ("everyday", "vreme", "Šta je termostat?", "Termostat je uređaj koji reguliše temperaturu."),
    ("everyday", "vreme", "Šta je klima uređaj?", "Klima uređaj je uređaj koji hladi ili greje vazduh u prostoriji."),
    ("everyday", "vreme", "Šta je grejalica?", "Grejalica je uređaj koji zagreva prostoriju."),
    ("everyday", "vreme", "Šta je ventilator?", "Ventilator je uređaj koji pokreće vazduh i hladi prostoriju."),
    ("everyday", "vreme", "Šta je frižider?", "Frižider je uređaj za hlađenje i čuvanje hrane."),
    ("everyday", "vreme", "Šta je zamrzivač?", "Zamrzivač je uređaj za zamrzavanje i čuvanje hrane na niskim temperaturama."),
    ("everyday", "vreme", "Šta je rerna?", "Rerna je deo šporeta za pečenje hrane."),
    ("everyday", "vreme", "Šta je mikrotalasna rerna?", "Mikrotalasna rerna je uređaj koji zagreva hranu mikrotalasima."),
    ("everyday", "vreme", "Šta je usisivač?", "Usisivač je uređaj za uklanjanje prašine i prljavštine sa površina."),
    ("everyday", "vreme", "Šta je veš mašina?", "Veš mašina je uređaj za pranje odeće."),
    ("everyday", "vreme", "Šta je mašina za sušenje veša?", "Mašina za sušenje veša je uređaj koji suši opranu odeću."),
    ("everyday", "vreme", "Šta je pegla?", "Pegla je uređaj za glačanje odeće."),
    ("everyday", "vreme", "Šta je bojler?", "Bojler je uređaj koji zagreva vodu."),
    ("everyday", "vreme", "Šta je slavina?", "Slavina je ventil kojim se pušta i zatvara voda."),
    ("everyday", "vreme", "Šta je tuš?", "Tuš je uređaj za tuširanje."),
    ("everyday", "vreme", "Šta je kada?", "Kada je posuda za kupanje."),
    ("everyday", "vreme", "Šta je umivaonik?", "Umivaonik je sudopera za pranje ruku i lica."),
    ("everyday", "vreme", "Šta je toalet?", "Toalet je prostorija sa WC šoljom."),
    ("everyday", "vreme", "Šta je WC šolja?", "WC šolja je sanitarija za obavljanje nužde."),
    ("everyday", "vreme", "Šta je tuš kabina?", "Tuš kabina je prostor ograđen za tuširanje."),
    ("everyday", "vreme", "Šta je ogledalo?", "Ogledalo je staklo koje reflektuje sliku."),
    ("everyday", "vreme", "Šta je češalj?", "Češalj je predmet za češljanje kose."),
    ("everyday", "vreme", "Šta je četkica za zube?", "Četkica za zube je predmet za pranje zuba."),
    ("everyday", "vreme", "Šta je sapun?", "Sapun je sredstvo za pranje i higijenu."),
    ("everyday", "vreme", "Šta je šampon?", "Šampon je sredstvo za pranje kose."),
    ("everyday", "vreme", "Šta je peškir?", "Peškir je komad tkanine za brisanje."),
    ("everyday", "vreme", "Šta je posteljina?", "Posteljina je skup tkanina za krevet."),
    ("everyday", "vreme", "Šta je jastuk?", "Jastuk je mekan predmet za podupiranje glave."),
    ("everyday", "vreme", "Šta je ćebe?", "Ćebe je debela tkanina za pokrivanje."),
    ("everyday", "vreme", "Šta je zavese?", "Zavese su tkanine koje vise na prozorima."),
    ("everyday", "vreme", "Šta je tepih?", "Tepih je tkani podni pokrivač."),
    ("everyday", "vreme", "Šta je parket?", "Parket je podna obloga od drveta."),
    ("everyday", "vreme", "Šta je pločica?", "Pločica je tvrdi materijal za oblaganje zidova i podova."),
    ("everyday", "vreme", "Šta je kreč?", "Kreč je materijal za bojenje zidova."),
    ("everyday", "vreme", "Šta je farba?", "Farba je materijal za bojenje površina."),
    ("everyday", "vreme", "Šta je lepak?", "Lepak je sredstvo za spajanje materijala."),
    ("everyday", "vreme", "Šta je makaze?", "Makaze su alat za sečenje."),
    ("everyday", "vreme", "Šta je čekić?", "Čekić je alat za udaranje i zabijanje eksera."),
    ("everyday", "vreme", "Šta je šrafciger?", "Šrafciger je alat za odvijanje i zavijanje šrafova."),
    ("everyday", "vreme", "Šta je ključ?", "Ključ je alat za otvaranje brave."),
    ("everyday", "vreme", "Šta je brava?", "Brava je mehanizam za zaključavanje vrata."),
    ("everyday", "vreme", "Šta je prozor?", "Prozor je otvor u zidu koji propušta svetlost i vazduh."),
    ("everyday", "vreme", "Šta je balkon?", "Balkon je ograđeni prostor na spoljnoj strani zgrade."),
    ("everyday", "vreme", "Šta je lift?", "Lift je uređaj za prevoz ljudi između spratova."),
    ("everyday", "vreme", "Šta je stepenište?", "Stepenište je niz stepenica koje povezuju spratove."),
    ("everyday", "vreme", "Šta je krov?", "Krov je gornji pokrivač zgrade."),
    ("everyday", "vreme", "Šta je temelj?", "Temelj je donji deo zgrade koji prenosi težinu na zemlju."),
    ("everyday", "vreme", "Šta je zid?", "Zid je vertikalna konstrukcija koja deli ili ograđuje prostor."),
    ("everyday", "vreme", "Šta je pod?", "Pod je donja površina prostorije."),
    ("everyday", "vreme", "Šta je plafon?", "Plafon je gornja površina prostorije."),
    ("everyday", "vreme", "Šta je soba?", "Soba je prostorija u stanu ili kući."),
    ("everyday", "vreme", "Šta je stan?", "Stan je skup prostorija namenjenih za stanovanje."),
    ("everyday", "vreme", "Šta je kuća?", "Kuća je zgrada u kojoj ljudi žive."),
    ("everyday", "vreme", "Šta je dvorište?", "Dvorište je ograđeni prostor oko kuće."),
    ("everyday", "vreme", "Šta je bašta?", "Bašta je zemljište na kome se gaje biljke."),
    ("everyday", "vreme", "Šta je taraba?", "Taraba je ograda oko dvorišta."),
    ("everyday", "vreme", "Šta je kapija?", "Kapija je velika vrata na ulazu u dvorište."),
    ("everyday", "vreme", "Šta je trotoar?", "Trotoar je deo ulice namenjen pešacima."),
    ("everyday", "vreme", "Šta je pešački prelaz?", "Pešački prelaz je obeleženi deo kolovoza za prelazak pešaka."),
    ("everyday", "vreme", "Šta je semafor?", "Semafor je uređaj koji reguliše saobraćaj svetlima."),
    ("everyday", "vreme", "Šta je zebra?", "Zebra je pešački prelaz obeležen belim prugama."),
    ("everyday", "vreme", "Šta je trolejbus?", "Trolejbus je električno vozilo za prevoz putnika."),
    ("everyday", "vreme", "Šta je tramvaj?", "Tramvaj je električno vozilo koje se kreće po šinama."),
    ("everyday", "vreme", "Šta je metro?", "Metro je gradski voz koji se kreće pod zemljom ili na posebnim šinama."),
    ("everyday", "vreme", "Šta je taksi?", "Taksi je vozilo koje prevazi putnike uz naplatu."),
    ("everyday", "vreme", "Šta je benzinska stanica?", "Benzinska stanica je mesto gde se vozila snabdevaju gorivom."),
    ("everyday", "vreme", "Šta je garaža?", "Garaža je prostor za parkiranje vozila."),
    ("everyday", "vreme", "Šta je parking?", "Parking je uređen prostor za parkiranje vozila."),
    ("everyday", "vreme", "Šta je raskrsnica?", "Raskrsnica je mesto gde se ukrštaju putevi."),
    ("everyday", "vreme", "Šta je kružni tok?", "Kružni tok je raskrsnica u kojoj se vozila kreću u krug."),
    ("everyday", "vreme", "Šta je autoput?", "Autoput je brza saobraćajnica sa odvojenim kolovozima."),
    ("everyday", "vreme", "Šta je most?", "Most je građevina koja spaja dve strane reke, doline ili puta."),
    ("everyday", "vreme", "Šta je tunel?", "Tunel je podzemni prolaz kroz brdo ili ispod vode."),
    ("everyday", "vreme", "Šta je pruga?", "Pruga je put od šina po kome se kreću vozovi."),
    ("everyday", "vreme", "Šta je luka?", "Luka je mesto gde brodovi pristaju i utovaruju robu."),
    ("everyday", "vreme", "Šta je marina?", "Marina je luka za manje brodove i jahte."),
    ("everyday", "vreme", "Šta je plaža?", "Plaža je obala pogodna za kupanje i odmor."),
    ("everyday", "vreme", "Šta je more?", "More je velika slana vodena površina."),
    ("everyday", "vreme", "Šta je okean?", "Okean je najveća vodena površina na Zemlji."),
    ("everyday", "vreme", "Šta je ostrvo?", "Ostrvo je deo kopna okružen vodom."),
    ("everyday", "vreme", "Šta je poluostrvo?", "Poluostrvo je deo kopna sa tri strane okružen vodom."),
    ("everyday", "vreme", "Šta je zaliv?", "Zaliv je deo mora koji ulazi u kopno."),
    ("everyday", "vreme", "Šta je moreuz?", "Moreuz je uzak prolaz između dve vodene površine."),
    ("everyday", "vreme", "Šta je kanal?", "Kanal je veštački ili prirodni vodeni put."),
    ("everyday", "vreme", "Šta je vodopad?", "Vodopad je mesto gde voda pada sa visine."),
    ("everyday", "vreme", "Šta je izvor?", "Izvor je mesto gde voda izbija iz zemlje."),
    ("everyday", "vreme", "Šta je potok?", "Potok je mali prirodni tok vode."),
    ("everyday", "vreme", "Šta je reka?", "Reka je prirodni tok vode koji teče ka moru ili jezeru."),
    ("everyday", "vreme", "Šta je jezero?", "Jezero je veća vodena površina okružena kopnom."),
    ("everyday", "vreme", "Šta je bara?", "Bara je manja vodena površina sa stajaćom vodom."),
    ("everyday", "vreme", "Šta je močvara?", "Močvara je vlažno zemljište prekriveno vodom i vegetacijom."),
    ("everyday", "vreme", "Šta je izvor vode?", "Izvor vode je mesto odakle voda izbija na površinu."),
    ("everyday", "vreme", "Šta je kišnica?", "Kišnica je voda koja pada kao kiša."),
    ("everyday", "vreme", "Šta je podzemna voda?", "Podzemna voda je voda koja se nalazi ispod Zemljine površine."),
    ("everyday", "vreme", "Šta je vodovod?", "Vodovod je sistem cevi za snabdevanje vodom."),
    ("everyday", "vreme", "Šta je kanalizacija?", "Kanalizacija je sistem cevi za odvod otpadne vode."),
    ("everyday", "vreme", "Šta je česma?", "Česma je uređaj za točenje vode."),
    ("everyday", "vreme", "Šta je bunar?", "Bunar je iskopana rupa iz koje se crpi podzemna voda."),
    ("everyday", "vreme", "Šta je pumpa?", "Pumpa je uređaj koji pokreće tečnost ili gas."),
    ("everyday", "vreme", "Šta je vodomer?", "Vodomer je uređaj koji meri potrošnju vode."),
    ("everyday", "vreme", "Šta je strujomer?", "Strujomer je uređaj koji meri potrošnju električne energije."),
    ("everyday", "vreme", "Šta je osigurač?", "Osigurač je deo električne instalacije koji štiti od preopterećenja."),
    ("everyday", "vreme", "Šta je produžni kabl?", "Produžni kabl je kabl sa više utičnica."),
    ("everyday", "vreme", "Šta je utičnica?", "Utičnica je mesto gde se uključuje električni uređaj."),
    ("everyday", "vreme", "Šta je prekidač?", "Prekidač je uređaj za uključivanje i isključivanje struje."),
    ("everyday", "vreme", "Šta je sijalica?", "Sijalica je uređaj koji proizvodi svetlost pomoću struje."),
    ("everyday", "vreme", "Šta je baterija?", "Baterija je uređaj koji skladišti električnu energiju."),
    ("everyday", "vreme", "Šta je punjač?", "Punjač je uređaj za punjenje baterije."),
    ("everyday", "vreme", "Šta je kabl?", "Kabl je izolovana žica za prenos struje ili signala."),
    ("everyday", "vreme", "Šta je žica?", "Žica je tanak metalni provodnik."),
    ("everyday", "vreme", "Šta je motor?", "Motor je uređaj koji pretvara energiju u kretanje."),
    ("everyday", "vreme", "Šta je točak?", "Točak je okrugli deo vozila koji omogućava kretanje."),
    ("everyday", "vreme", "Šta je guma?", "Guma je spoljni deo točka napravljen od gume."),
    ("everyday", "vreme", "Šta je kočnica?", "Kočnica je uređaj za zaustavljanje vozila."),
    ("everyday", "vreme", "Šta je volan?", "Volan je uređaj za upravljanje vozilom."),
    ("everyday", "vreme", "Šta je menjač?", "Menjač je deo vozila koji prenosi snagu motora na točkove."),
    ("everyday", "vreme", "Šta je kvačilo?", "Kvačilo je deo vozila koji povezuje i razdvaja motor i menjač."),
    ("everyday", "vreme", "Šta je akumulator?", "Akumulator je baterija u vozilu koja napaja električni sistem."),
    ("everyday", "vreme", "Šta je far?", "Far je svetlo na prednjem delu vozila."),
    ("everyday", "vreme", "Šta je migavac?", "Migavac je svetlo koje pokazuje skretanje vozila."),
    ("everyday", "vreme", "Šta je brisač?", "Brisač je uređaj koji čisti vetrobransko staklo od kiše."),
    ("everyday", "vreme", "Šta je vetrobransko staklo?", "Vetrobransko staklo je prednje staklo vozila."),
    ("everyday", "vreme", "Šta je retrovizor?", "Retrovizor je ogledalo koje omogućava pogled unazad."),
    ("everyday", "vreme", "Šta je pojas?", "Pojas je sigurnosni sistem u vozilu koji štiti putnike."),
    ("everyday", "vreme", "Šta je vazdušni jastuk?", "Vazdušni jastuk je sigurnosni sistem koji se naduva pri sudaru."),
    ("everyday", "vreme", "Šta je saobraćajna nesreća?", "Saobraćajna nesreća je događaj u kome učestvuju vozila i nastane šteta ili povreda."),
    ("everyday", "vreme", "Šta je brzina kretanja?", "Brzina kretanja je pređeni put u jedinici vremena."),
    ("everyday", "vreme", "Šta je ograničenje brzine?", "Ograničenje brzine je najveća dozvoljena brzina na putu."),
    ("everyday", "vreme", "Šta je alkohol?", "Alkohol je supstanca koja se nalazi u pićima i može uticati na sposobnost upravljanja vozilom."),
    ("everyday", "vreme", "Zašto ne treba voziti pod uticajem alkohola?", "Alkohol usporava reakcije i povećava rizik od saobraćajne nesreće."),
    ("everyday", "vreme", "Šta je sigurnosni pojas?", "Sigurnosni pojas je traka koja drži putnika u sedištu tokom vožnje."),
    ("everyday", "vreme", "Šta je kaciga?", "Kaciga je zaštitna oprema za glavu."),
    ("everyday", "vreme", "Zašto treba nositi kacigu na biciklu?", "Kaciga štiti glavu od povreda pri padu."),
    ("everyday", "vreme", "Šta je pešački prelaz?", "Pešački prelaz je deo ulice gde pešaci prelaze kolovoz."),
    ("everyday", "vreme", "Kako treba prelaziti ulicu?", "Ulicu treba prelaziti na pešačkom prelazu, uz proveru saobraćaja."),
    ("everyday", "vreme", "Šta je trotoar?", "Trotoar je deo ulice za pešake."),
    ("everyday", "vreme", "Šta je biciklistička staza?", "Biciklistička staza je deo puta namenjen biciklistima."),
    ("everyday", "vreme", "Šta je javni prevoz?", "Javni prevoz je sistem autobusa, tramvaja, trolejbusa i vozova za prevoz putnika."),
    ("everyday", "vreme", "Šta je karta?", "Karta je dokument koji dokazuje pravo na prevoz ili ulaz."),
    ("everyday", "vreme", "Šta je red vožnje?", "Red vožnje je raspored polazaka i dolazaka prevoznih sredstava."),
    ("everyday", "vreme", "Šta je stanica?", "Stanica je mesto gde prevozna sredstva staju radi ulaska i izlaska putnika."),
    ("everyday", "vreme", "Šta je peron?", "Peron je uređena platforma pored šina ili stajališta."),
    ("everyday", "vreme", "Šta je vozni red?", "Vozni red je raspored kretanja vozova ili autobusa."),
    ("everyday", "vreme", "Šta je polazak?", "Polazak je trenutak kada vozilo kreće sa stanice."),
    ("everyday", "vreme", "Šta je dolazak?", "Dolazak je trenutak kada vozilo stigne na odredište."),
    ("everyday", "vreme", "Šta je kašnjenje?", "Kašnjenje je zakašnjenje vozila u odnosu na red vožnje."),
    ("everyday", "vreme", "Šta je presedanje?", "Presedanje je prelazak sa jednog prevoznog sredstva na drugo."),
    ("everyday", "vreme", "Šta je povratna karta?", "Povratna karta važi za putovanje tamo i nazad."),
    ("everyday", "vreme", "Šta je jednosmerna karta?", "Jednosmerna karta važi samo za putovanje u jednom smeru."),
    ("everyday", "vreme", "Šta je rezervacija?", "Rezervacija je unapred osigurano mesto ili usluga."),
    ("everyday", "vreme", "Šta je otkazivanje?", "Otkazivanje je poništavanje rezervacije ili usluge."),
    ("everyday", "vreme", "Šta je putno osiguranje?", "Putno osiguranje pokriva troškove lečenja i drugih problema tokom putovanja."),
    ("everyday", "vreme", "Šta je granica?", "Granica je linija koja razdvaja dve države."),
    ("everyday", "vreme", "Šta je carina?", "Carina je služba koja kontroliše robu koja prelazi granicu."),
    ("everyday", "vreme", "Šta je pasoš?", "Pasoš je javna isprava koja dokazuje identitet i državljanstvo u inostranstvu."),
    ("everyday", "vreme", "Šta je lična karta?", "Lična karta je dokument koji dokazuje identitet građanina."),
    ("everyday", "vreme", "Šta je vozačka dozvola?", "Vozačka dozvola je dokument koji dokazuje pravo na upravljanje vozilom."),
    ("everyday", "vreme", "Šta je zdravstvena knjižica?", "Zdravstvena knjižica je dokument koji sadrži podatke o zdravstvenom osiguranju."),
    ("everyday", "vreme", "Šta je rodni list?", "Rodni list je dokument koji dokazuje rođenje i identitet."),
    ("everyday", "vreme", "Šta je venčani list?", "Venčani list je dokument koji dokazuje sklapanje braka."),
    ("everyday", "vreme", "Šta je smrtovnica?", "Smrtovnica je dokument koji dokazuje smrt osobe."),
    ("everyday", "vreme", "Šta je poreska prijava?", "Poreska prijava je dokument kojim se prijavljuju prihodi radi oporezivanja."),
    ("everyday", "vreme", "Šta je račun?", "Račun je dokument o obavljenoj kupovini ili usluzi."),
    ("everyday", "vreme", "Šta je garancija?", "Garancija je obećanje prodavca da će proizvod raditi ispravno u garantnom roku."),
    ("everyday", "vreme", "Šta je reklamacija?", "Reklamacija je prigovor na neispravan proizvod ili uslugu."),
    ("everyday", "vreme", "Šta je popust?", "Popust je smanjenje cene proizvoda ili usluge."),
    ("everyday", "vreme", "Šta je PDV?", "PDV je porez na dodatu vrednost koji se plaća pri kupovini robe i usluga."),
    ("everyday", "vreme", "Šta je kusur?", "Kusur je novac koji prodavac vraća kupcu."),
    ("everyday", "vreme", "Šta je kartica?", "Kartica je plastični dokument za plaćanje ili identifikaciju."),
    ("everyday", "vreme", "Šta je bankomat?", "Bankomat je uređaj za podizanje novca sa računa."),
    ("everyday", "vreme", "Šta je račun u banci?", "Račun u banci je mesto gde se čuva novac i evidentiraju transakcije."),
    ("everyday", "vreme", "Šta je štednja?", "Štednja je odvajanje dela novca za budućnost."),
    ("everyday", "vreme", "Šta je budžet domaćinstva?", "Budžet domaćinstva je plan prihoda i troškova jedne porodice."),
    ("everyday", "vreme", "Šta je kirija?", "Kirija je naknada koju stanar plaća vlasniku za korišćenje stana."),
    ("everyday", "vreme", "Šta je račun za struju?", "Račun za struju je dokument o potrošnji električne energije i iznosu za plaćanje."),
    ("everyday", "vreme", "Šta je račun za vodu?", "Račun za vodu je dokument o potrošnji vode i iznosu za plaćanje."),
    ("everyday", "vreme", "Šta je grejanje?", "Grejanje je sistem za zagrevanje prostorija."),
    ("everyday", "vreme", "Šta je klima?", "Klima je uređaj za hlađenje i grejanje vazduha."),
    ("everyday", "vreme", "Šta je ventilacija?", "Ventilacija je sistem za razmenu vazduha u prostoriji."),
    ("everyday", "vreme", "Šta je izolacija?", "Izolacija je materijal koji sprečava gubitak toplote ili zvuka."),
    ("everyday", "vreme", "Šta je vodonik?", "Vodonik je najlakši hemijski element."),
    ("everyday", "vreme", "Šta je kiseonik?", "Kiseonik je gas neophodan za disanje i sagorevanje."),
    ("everyday", "vreme", "Šta je azot?", "Azot je gas koji čini najveći deo Zemljine atmosfere."),
    ("everyday", "vreme", "Šta je ugljenik?", "Ugljenik je hemijski element koji je osnova svih organskih jedinjenja."),
    ("everyday", "vreme", "Šta je zlato?", "Zlato je plemeniti metal hemijskog simbola Au."),
    ("everyday", "vreme", "Šta je srebro?", "Srebro je plemeniti metal hemijskog simbola Ag."),
    ("everyday", "vreme", "Šta je gvožđe?", "Gvožđe je metal hemijskog simbola Fe."),
    ("everyday", "vreme", "Šta je voda?", "Voda je hemijsko jedinjenje vodonika i kiseonika."),
    ("everyday", "vreme", "Šta je so?", "So je kristalna supstanca koja se koristi za začinjavanje hrane."),
    ("everyday", "vreme", "Šta je šećer?", "Šećer je slatka supstanca koja se koristi u hrani."),
    ("everyday", "vreme", "Šta je brašno?", "Brašno je proizvod od mlevenog žita."),
    ("everyday", "vreme", "Šta je ulje?", "Ulje je tečna mast biljnog ili životinjskog porekla."),
    ("everyday", "vreme", "Šta je sirće?", "Sirće je kisela tečnost koja se koristi u hrani."),
    ("everyday", "vreme", "Šta je med?", "Med je slatka supstanca koju proizvode pčele."),
    ("everyday", "vreme", "Šta je mleko?", "Mleko je bela tečnost koju proizvode sisari."),
    ("everyday", "vreme", "Šta je sir?", "Sir je mlečni proizvod koji se dobija zgrušavanjem mleka."),
    ("everyday", "vreme", "Šta je jogurt?", "Jogurt je fermentisani mlečni proizvod."),
    ("everyday", "vreme", "Šta je hleb?", "Hleb je pekarski proizvod od brašna, vode i kvasca."),
    ("everyday", "vreme", "Šta je kolač?", "Kolač je slatki pekarski proizvod."),
    ("everyday", "vreme", "Šta je torta?", "Torta je slatki kolač koji se često pravi za proslave."),
    ("everyday", "vreme", "Šta je sladoled?", "Sladoled je smrznuti slatki desert."),
    ("everyday", "vreme", "Šta je čokolada?", "Čokolada je slatki proizvod od kakaa."),
    ("everyday", "vreme", "Šta je voće?", "Voće je jestivi plod biljke."),
    ("everyday", "vreme", "Šta je povrće?", "Povrće je jestivi deo biljke koji se koristi u ishrani."),
    ("everyday", "vreme", "Šta je meso?", "Meso je mišićno tkivo životinja koje se koristi kao hrana."),
    ("everyday", "vreme", "Šta je riba?", "Riba je životinja koja živi u vodi i koristi se kao hrana."),
    ("everyday", "vreme", "Šta je jaje?", "Jaje je proizvod ptica i drugih životinja iz koga se razvija mladunče."),
    ("everyday", "vreme", "Šta je povrće?", "Povrće je biljna hrana bogata vitaminima i vlaknima."),
    ("everyday", "vreme", "Šta je vitamini?", "Vitamini su organske materije potrebne organizmu u malim količinama."),
    ("everyday", "vreme", "Šta je minerali?", "Minerali su neorganske materije potrebne organizmu za normalno funkcionisanje."),
    ("everyday", "vreme", "Šta je proteini?", "Proteini su hranljive materije građene od aminokiselina."),
    ("everyday", "vreme", "Šta je ugljeni hidrati?", "Ugljeni hidrati su hranljive materije koje organizmu daju energiju."),
    ("everyday", "vreme", "Šta je masti?", "Masti su hranljive materije koje služe kao izvor energije."),
    ("everyday", "vreme", "Šta je vlakna?", "Vlakna su biljni delovi hrane koji pomažu varenju."),
    ("everyday", "vreme", "Šta je kalorija?", "Kalorija je jedinica za količinu energije koju hrana sadrži."),
    ("everyday", "vreme", "Šta je hidratacija?", "Hidratacija je unos dovoljne količine vode u organizam."),
    ("everyday", "vreme", "Šta je imunitet?", "Imunitet je sposobnost organizma da se brani od bolesti."),
    ("everyday", "vreme", "Šta je alergija?", "Alergija je preterana reakcija imunog sistema na neku supstancu."),
    ("everyday", "vreme", "Šta je infekcija?", "Infekcija je prodor mikroorganizama u organizam i njihovo razmnožavanje."),
    ("everyday", "vreme", "Šta je temperatura tela?", "Temperatura tela je mera toplote ljudskog organizma."),
    ("everyday", "vreme", "Šta je puls?", "Puls je broj otkucaja srca u minuti."),
    ("everyday", "vreme", "Šta je krvni pritisak?", "Krvni pritisak je sila kojom krv deluje na zidove krvnih sudova."),
    ("everyday", "vreme", "Šta je disanje?", "Disanje je proces razmene gasova između organizma i okoline."),
    ("everyday", "vreme", "Šta je san?", "San je stanje odmora u kome se telo i mozak oporavljaju."),
    ("everyday", "vreme", "Šta je odmor?", "Odmor je period bez rada i napora koji služi oporavku."),
    ("everyday", "vreme", "Šta je fizička aktivnost?", "Fizička aktivnost je svako kretanje tela koje troši energiju."),
    ("everyday", "vreme", "Šta je vežba?", "Vežba je ponavljana fizička aktivnost koja razvija snagu ili izdržljivost."),
    ("everyday", "vreme", "Šta je istezanje?", "Istezanje je vežba koja povećava pokretljivost mišića."),
    ("everyday", "vreme", "Šta je zagrevanje?", "Zagrevanje je priprema tela za fizičku aktivnost."),
    ("everyday", "vreme", "Šta je hlađenje posle vežbe?", "Hlađenje posle vežbe pomaže telu da se postupno vrati u mirno stanje."),
    ("everyday", "vreme", "Šta je povreda?", "Povreda je oštećenje tela izazvano udarcem, padom ili preteranim naporom."),
    ("everyday", "vreme", "Šta je modrica?", "Modrica je promena boje kože nastala zbog krvarenja ispod kože."),
    ("everyday", "vreme", "Šta je oteklina?", "Oteklina je povećanje zapremine tkiva zbog nakupljanja tečnosti."),
    ("everyday", "vreme", "Šta je zavoj?", "Zavoj je materijal kojim se pokriva i štiti rana."),
    ("everyday", "vreme", "Šta je flaster?", "Flaster je lepljiva traka za zaštitu manjih rana."),
    ("everyday", "vreme", "Šta je dezinfekcija?", "Dezinfekcija je uništavanje mikroorganizama na površinama ili u ranama."),
    ("everyday", "vreme", "Šta je sterilizacija?", "Sterilizacija je potpuno uništavanje svih mikroorganizama."),
    ("everyday", "vreme", "Šta je injekcija?", "Injekcija je ubrizgavanje tečnosti u organizam pomoću igle."),
    ("everyday", "vreme", "Šta je tableta?", "Tableta je lek u obliku male čvrste pločice."),
    ("everyday", "vreme", "Šta je sirup?", "Sirup je lek u obliku guste tečnosti."),
    ("everyday", "vreme", "Šta je recept?", "Recept je lekarsko uputstvo za izdavanje i upotrebu leka."),
    ("everyday", "vreme", "Šta je apoteka?", "Apoteka je mesto gde se izdaju lekovi."),
    ("everyday", "vreme", "Šta je bolnica?", "Bolnica je ustanova u kojoj se leče bolesni ljudi."),
    ("everyday", "vreme", "Šta je ambulanta?", "Ambulanta je zdravstvena ustanova za preglede i manje intervencije."),
    ("everyday", "vreme", "Šta je lekar?", "Lekar je osoba koja leči bolesne ljude."),
    ("everyday", "vreme", "Šta je medicinska sestra?", "Medicinska sestra je osoba koja pomaže lekaru u lečenju i nezi pacijenata."),
    ("everyday", "vreme", "Šta je pacijent?", "Pacijent je osoba koja se leči."),
    ("everyday", "vreme", "Šta je dijagnoza?", "Dijagnoza je utvrđivanje bolesti na osnovu simptoma i pregleda."),
    ("everyday", "vreme", "Šta je terapija?", "Terapija je način lečenja bolesti."),
    ("everyday", "vreme", "Šta je operacija?", "Operacija je hirurški zahvat kojim se leči bolest ili povreda."),
    ("everyday", "vreme", "Šta je rehabilitacija?", "Rehabilitacija je proces vraćanja zdravlja i funkcija posle bolesti ili povrede."),
    ("everyday", "vreme", "Šta je prevencija?", "Prevencija je sprečavanje bolesti ili problema pre nego što nastanu."),
    ("everyday", "vreme", "Šta je higijena?", "Higijena je skup mera za očuvanje čistoće i zdravlja."),
    ("everyday", "vreme", "Šta je sanitacija?", "Sanitacija je skup mera za održavanje čistoće i sprečavanje infekcija."),
    ("everyday", "vreme", "Šta je karantin?", "Karantin je izolacija radi sprečavanja širenja zarazne bolesti."),
    ("everyday", "vreme", "Šta je epidemija?", "Epidemija je brzo širenje zarazne bolesti među stanovništvom."),
    ("everyday", "vreme", "Šta je pandemija?", "Pandemija je epidemija koja se širi na više kontinenata."),
    ("everyday", "vreme", "Šta je vakcinacija?", "Vakcinacija je davanje vakcine radi stvaranja zaštite od bolesti."),
    ("everyday", "vreme", "Šta je imunitet?", "Imunitet je sposobnost organizma da se brani od bolesti."),
    ("everyday", "vreme", "Šta je zdravlje?", "Zdravlje je stanje potpunog fizičkog, mentalnog i socijalnog blagostanja."),
    ("everyday", "vreme", "Šta je bolest?", "Bolest je poremećaj zdravlja koji izaziva simptome."),
    ("everyday", "vreme", "Šta je simptom?", "Simptom je znak bolesti koji pacijent oseća ili pokazuje."),
    ("everyday", "vreme", "Šta je sindrom?", "Sindrom je skup simptoma koji se javljaju zajedno."),
    ("everyday", "vreme", "Šta je virus?", "Virus je sitna čestica koja se razmnožava unutar živih ćelija."),
    ("everyday", "vreme", "Šta je bakterija?", "Bakterija je jednoćelijski organizam."),
    ("everyday", "vreme", "Šta je gljiva?", "Gljiva je živi organizam koji nije ni biljka ni životinja."),
    ("everyday", "vreme", "Šta je parazit?", "Parazit je organizam koji živi na račun drugog organizma."),
    ("everyday", "vreme", "Šta je antibiotik?", "Antibiotik je lek koji uništava bakterije ili sprečava njihovo razmnožavanje."),
    ("everyday", "vreme", "Šta je analgetik?", "Analgetik je lek protiv bolova."),
    ("everyday", "vreme", "Šta je antipiretik?", "Antipiretik je lek koji snižava telesnu temperaturu."),
    ("everyday", "vreme", "Šta je vitamin C?", "Vitamin C je vitamin rastvorljiv u vodi koji pomaže imunitetu."),
    ("everyday", "vreme", "Šta je vitamin D?", "Vitamin D je vitamin koji pomaže apsorpciju kalcijuma i zdravlje kostiju."),
    ("everyday", "vreme", "Šta je gvožđe u organizmu?", "Gvožđe je mineral neophodan za prenos kiseonika u krvi."),
    ("everyday", "vreme", "Šta je kalcijum?", "Kalcijum je mineral neophodan za kosti i zube."),
    ("everyday", "vreme", "Šta je protein?", "Protein je hranljiva materija građena od aminokiselina."),
    ("everyday", "vreme", "Šta je ugljeni hidrat?", "Ugljeni hidrat je hranljiva materija koja organizmu daje energiju."),
    ("everyday", "vreme", "Šta je mast?", "Mast je hranljiva materija koja služi kao izvor energije i zaštita organizma."),
    ("everyday", "vreme", "Šta je vlakno?", "Vlakno je biljni deo hrane koji pomaže varenju."),
    ("everyday", "vreme", "Šta je voda u organizmu?", "Voda je najvažnija tečnost u organizmu i čini veći deo telesne mase."),
    ("everyday", "vreme", "Šta je metabolizam?", "Metabolizam je skup hemijskih procesa koji se odvijaju u organizmu."),
    ("everyday", "vreme", "Šta je energija?", "Energija je sposobnost tela ili sistema da izvrši rad."),
    ("everyday", "vreme", "Šta je kalorija?", "Kalorija je jedinica za količinu energije koju hrana sadrži."),
    ("everyday", "vreme", "Šta je indeks telesne mase?", "Indeks telesne mase je mera odnosa težine i visine tela."),
    ("everyday", "vreme", "Šta je dijeta?", "Dijeta je način ishrane prilagođen određenom cilju ili zdravstvenom stanju."),
    ("everyday", "vreme", "Šta je vegetarijanstvo?", "Vegetarijanstvo je način ishrane koji ne uključuje meso."),
    ("everyday", "vreme", "Šta je veganstvo?", "Veganstvo je način ishrane koji ne uključuje proizvode životinjskog porekla."),
    ("everyday", "vreme", "Šta je alergen?", "Alergen je supstanca koja izaziva alergijsku reakciju."),
    ("everyday", "vreme", "Šta je intolerancija na hranu?", "Intolerancija na hranu je nemogućnost organizma da svari određenu hranu."),
    ("everyday", "vreme", "Šta je trovanje hranom?", "Trovanje hranom je bolest izazvana hranom koja sadrži štetne mikroorganizme ili toksine."),
    ("everyday", "vreme", "Šta je higijena hrane?", "Higijena hrane je skup mera za bezbedno rukovanje, čuvanje i pripremu hrane."),
    ("everyday", "vreme", "Šta je rok trajanja?", "Rok trajanja je datum do koga proizvod treba upotrebiti."),
    ("everyday", "vreme", "Šta je hladnjak?", "Hladnjak je uređaj za hlađenje i čuvanje hrane."),
    ("everyday", "vreme", "Šta je zamrzivač?", "Zamrzivač je uređaj za zamrzavanje i čuvanje hrane."),
    ("everyday", "vreme", "Šta je mikrotalasna?", "Mikrotalasna rerna je uređaj koji zagreva hranu mikrotalasima."),
    ("everyday", "vreme", "Šta je rerna?", "Rerna je deo šporeta za pečenje hrane."),
    ("everyday", "vreme", "Šta je šporet?", "Šporet je uređaj za kuvanje i pečenje hrane."),
    ("everyday", "vreme", "Šta je ringla?", "Ringla je grejna ploča na šporetu."),
    ("everyday", "vreme", "Šta je lonac?", "Lonac je posuda za kuvanje."),
    ("everyday", "vreme", "Šta je tiganj?", "Tiganj je plitka posuda za prženje."),
    ("everyday", "vreme", "Šta je tanjir?", "Tanjir je posuda za serviranje hrane."),
    ("everyday", "vreme", "Šta je činija?", "Činija je duboka posuda za serviranje hrane."),
    ("everyday", "vreme", "Šta je šolja?", "Šolja je posuda za piće."),
    ("everyday", "vreme", "Šta je čaša?", "Čaša je posuda za piće."),
    ("everyday", "vreme", "Šta je kašika?", "Kašika je pribor za jelo i mešanje."),
    ("everyday", "vreme", "Šta je viljuška?", "Viljuška je pribor za jelo."),
    ("everyday", "vreme", "Šta je nož?", "Nož je alat sa oštricom za sečenje."),
    ("everyday", "vreme", "Šta je salveta?", "Salveta je papirna ili platnena krpa za brisanje usta i ruku."),
    ("everyday", "vreme", "Šta je stolnjak?", "Stolnjak je tkanina kojom se prekriva sto."),
    ("everyday", "vreme", "Šta je poslužavnik?", "Poslužavnik je plitka ploča za nošenje hrane i pića."),
    ("everyday", "vreme", "Šta je frižider?", "Frižider je uređaj za hlađenje i čuvanje hrane."),
    ("everyday", "vreme", "Šta je zamrzivač?", "Zamrzivač je uređaj za zamrzavanje i čuvanje hrane."),
]

# Fact cleanup and deterministic generators

_FACT_DROP = {
    "Koje je najveće ostrvo u Srbiji?",
    "Koje godine je osnovana srednjovekovna srpska država Raška?",
    "Koje godine je Kosovo postalo deo srpske države?",
    "Koje jezero se nalazi kod Novog Sada?",
    "Koja je najpoznatija srpska slava?",
    "Koje godine je Srbija postala članica Ujedinjenih nacija?",
    "Ko je izumeo prvi telefon?",
}


# question -> (category, subcategory, question, answer)
_FACT_OVERRIDES = {
    "Koliko svetlost putuje u sekundi?": (
        "science", "astronomija", "Kojom brzinom putuje svetlost?",
        "Svetlost putuje brzinom od približno 300.000 kilometara u sekundi.",
    ),
    "Da li je pauk insekt?": (
        "science", "biologija", "Da li je pauk insekt?",
        "Ne, pauk pripada paukoobrazima, a ne insektima.",
    ),
    "Koji organ vardi hranu?": (
        "science", "telo", "Koji organ vari hranu?",
        "Želudac vari hranu.",
    ),
    "Koje more je najslanije na svetu?": (
        "geography", "jezera", "Koje jezero je najslanije na svetu?",
        "Mrtvo more je najslanije jezero na svetu.",
    ),
    "Koji moreuz spaja Crno more i Sredozemno more?": (
        "geography", "moreuzi", "Koji moreuzi spajaju Crno more i Sredozemno more?",
        "Bosfor i Dardaneli spajaju Crno more i Sredozemno more.",
    ),
    "Koje godine je osnovana Ujedinjena nacija?": (
        "history_tech", "istorija", "Koje godine su osnovane Ujedinjene nacije?",
        "Ujedinjene nacije osnovane su 1945. godine.",
    ),
    "Koje godine je padao komunizam u Istočnoj Evropi?": (
        "history_tech", "istorija", "Kada je pao komunizam u Istočnoj Evropi?",
        "Komunizam u Istočnoj Evropi pao je krajem 1989. godine.",
    ),
    "Ko je izumeo telefon?": (
        "history_tech", "pronalasci", "Ko je izumeo telefon?",
        "Aleksandar Grejam Bel je izumeo telefon.",
    ),
    "Ko je izumeo sijalicu?": (
        "history_tech", "pronalasci", "Ko je usavršio praktičnu sijalicu?",
        "Tomas Edison je usavršio praktičnu sijalicu.",
    ),
    "Ko je izumeo parnu mašinu?": (
        "history_tech", "pronalasci", "Ko je usavršio parnu mašinu?",
        "Džejms Vat je usavršio parnu mašinu.",
    ),
    "Šta je cloud?": (
        "history_tech", "internet", "Šta je računarstvo u oblaku (cloud)?",
        "Računarstvo u oblaku je korišćenje računarskih resursa preko interneta.",
    ),
    "Šta je backup?": (
        "history_tech", "internet", "Šta je rezervna kopija (backup)?",
        "Rezervna kopija je kopija podataka sačuvana za slučaj gubitka ili kvara.",
    ),
    "Šta je phishing?": (
        "everyday", "sigurnost", "Šta je fišing (phishing)?",
        "Fišing je prevara kojom se lažnim porukama pokušava dobiti poverljive informacije.",
    ),
    "Koji nacionalni park se nalazi na jugozapadu Srbije?": (
        "serbia", "geografija", "Koji nacionalni park se nalazi na zapadu Srbije?",
        "Nacionalni park Tara se nalazi na zapadu Srbije.",
    ),
    "Koji grad je poznat po mostu na Drini?": (
        "geography", "geografija_sveta", "Koji grad je poznat po mostu na Drini?",
        "Višegrad je poznat po mostu na Drini.",
    ),
    "Koji je najveći verski praznik u Srbiji?": (
        "serbia", "kultura", "Koji je najveći hrišćanski praznik?",
        "Uskrs je najveći hrišćanski praznik.",
    ),
    "Koje godine je Srbija i Crna Gora promenila ime u Srbija?": (
        "serbia", "istorija", "Koje godine je Srbija postala samostalna država?",
        "Srbija je postala samostalna država 2006. godine.",
    ),
    "Šta je taksi?": (
        "everyday", "dom_i_svakodnevica", "Šta je taksi?",
        "Taksi je vozilo koje prevozi putnike uz naplatu.",
    ),
    "Šta je kada?": (
        "everyday", "dom_i_svakodnevica", "Šta je kada?",
        "Kada je velika posuda za kupanje.",
    ),
    "Šta je umivaonik?": (
        "everyday", "dom_i_svakodnevica", "Šta je umivaonik?",
        "Umivaonik je posuda za pranje ruku i lica.",
    ),
    "Šta je guma?": (
        "everyday", "dom_i_svakodnevica", "Šta je guma?",
        "Guma je elastični deo točka koji omogućava prianjanje na podlogu.",
    ),
    "Šta je hardver?": (
        "history_tech", "tehnologija", "Šta je hardver?",
        "Hardver čine fizički delovi računara.",
    ),
    "Šta je pluća?": (
        "science", "telo", "Šta su pluća?",
        "Pluća su organi u kojima se odvija razmena gasova.",
    ),
    "Šta je gusle?": (
        "serbia", "kultura", "Šta su gusle?",
        "Gusle su tradicionalni srpski žičani instrument.",
    ),
    "Šta je rosa?": (
        "everyday", "vreme_i_klima", "Šta je rosa?",
        "Rosa je sitna kapljica vode koja se ujutru pojavljuje na biljkama.",
    ),
    "Šta je zavese?": (
        "everyday", "dom_i_svakodnevica", "Šta su zavese?",
        "Zavese su tkanine koje vise na prozorima.",
    ),
    "Šta je makaze?": (
        "everyday", "dom_i_svakodnevica", "Šta su makaze?",
        "Makaze su alat za sečenje.",
    ),
    "Šta je vitamini?": (
        "everyday", "zdravlje", "Šta su vitamini?",
        "Vitamini su organske materije potrebne organizmu u malim količinama.",
    ),
    "Šta je minerali?": (
        "everyday", "zdravlje", "Šta su minerali?",
        "Minerali su neorganske materije potrebne organizmu za normalno funkcionisanje.",
    ),
    "Šta je proteini?": (
        "everyday", "zdravlje", "Šta su proteini?",
        "Proteini su hranljive materije građene od aminokiselina.",
    ),
    "Šta je ugljeni hidrati?": (
        "everyday", "zdravlje", "Šta su ugljeni hidrati?",
        "Ugljeni hidrati su hranljive materije koje organizmu daju energiju.",
    ),
    "Šta je masti?": (
        "everyday", "zdravlje", "Šta su masti?",
        "Masti su hranljive materije koje služe kao izvor energije.",
    ),
    "Šta je vlakna?": (
        "everyday", "zdravlje", "Šta su vlakna?",
        "Vlakna su biljni delovi hrane koji pomažu varenju.",
    ),
    "Šta je saobraćajna nesreća?": (
        "everyday", "svakodnevni_zivot", "Šta je saobraćajna nesreća?",
        "Saobraćajna nesreća je događaj u kome učestvuju vozila i nastaje šteta ili povreda.",
    ),
    "Šta je rezervacija?": (
        "everyday", "putovanja", "Šta je rezervacija?",
        "Rezervacija je unapred obezbeđeno mesto ili usluga.",
    ),
    "Koliko je dugačko olimpijsko plivanje?": (
        "everyday", "sport", "Kolika je dužina olimpijskog bazena?",
        "Olimpijski bazen je dug 50 metara.",
    ),
    "Koliko igrača ima teniski meč?": (
        "everyday", "sport", "Koliko igrača učestvuje u teniskom meču?",
        "U tenisu igraju jedan na jedan ili dva na dva.",
    ),
    "Šta treba raditi kod blagog opekotina?": (
        "everyday", "zdravlje", "Šta treba raditi kod blage opekotine?",
        "Blagu opekotinu treba hladiti mlakom vodom i pokriti čistim zavojem.",
    ),
    "Kako se čisti kupaonica?": (
        "everyday", "dom_i_svakodnevica", "Kako se čisti kupatilo?",
        "Kupatilo se čisti sredstvom za sanitarije i ispira vodom.",
    ),
    "Kako se odmače sudovi?": (
        "everyday", "dom_i_svakodnevica", "Kako se peru sudovi?",
        "Sudovi se peru toplom vodom i deterdžentom, a zatim ispiraju.",
    ),
    "Kako se zove mesto gde avioni polijeću i sleću?": (
        "everyday", "putovanja", "Kako se zove mesto gde avioni uzleću i sleću?",
        "Aerodrom je mesto gde avioni uzleću i sleću.",
    ),
    "Šta je sigurnosni pojas?": (
        "everyday", "svakodnevni_zivot", "Šta je bezbednosni pojas?",
        "Bezbednosni pojas je traka koja drži putnika u sedištu tokom vožnje.",
    ),
    "Šta je recept?": (
        "everyday", "zdravlje", "Šta je recept?",
        "Recept je lekarsko uputstvo za izdavanje i upotrebu leka.",
    ),
    "Šta je pojas?": (
        "everyday", "svakodnevni_zivot", "Šta je pojas?",
        "Pojas je bezbednosni sistem u vozilu koji štiti putnike.",
    ),
    "Šta je vazdušni jastuk?": (
        "everyday", "svakodnevni_zivot", "Šta je vazdušni jastuk?",
        "Vazdušni jastuk je bezbednosni sistem koji se naduva pri sudaru.",
    ),
}


def _infer_everyday_subcategory(question):
    q = question.casefold()
    health_keys = (
        "zdrav", "bolest", "lekar", "simptom", "virus", "bakterij", "gljiv",
        "parazit", "antibiotik", "analgetik", "vitamin", "kalcijum", "protein",
        "kalorij", "dijet", "ishran", "alerg", "infekcij", "temperatura tela",
        "puls", "krvni pritisak", "disanje", "san", "odmor", "fizičk", "vežb",
        "povred", "modric", "oteklin", "zavoj", "flaster", "dezinfek", "steriliz",
        "injekcij", "tablet", "sirup", "recept", "apotek", "bolnic", "ambulant",
        "pacijent", "dijagnoz", "terapij", "operacij", "rehabilit", "prevencij",
        "higijen", "sanitac", "karantin", "epidemij", "pandemij", "vakcin", "imunitet",
    )
    weather_keys = (
        "kiša", "sneg", "vetar", "oluja", "munja", "grom", "duga", "magla", "mraz",
        "rosa", "temperatur", "vlažnost", "atmosferski pritisak", "klima", "globalno zagrevanje",
        "staklene bašte", "godišnjeg doba", "proleće", "leto", "jesen", "zima", "ledište", "ključanje",
    )
    food_keys = (
        "hran", "jelo", "kuva", "šećer", "so ", "brašno", "ulje", "sirće", "med", "mleko",
        "sir", "jogurt", "hleb", "kolač", "torta", "sladoled", "čokolada", "voće", "povrće",
        "meso", "riba", "jaje", "hidrat", "obrok", "doručak", "piće", "voda",
    )
    daily_keys = (
        "vozil", "auto", "bicikl", "saobrać", "ulic", "stanic", "voz", "taksi", "kart",
        "putovanj", "aerodrom", "granic", "carin", "pasoš", "dokument", "novac", "račun",
        "banka", "kupov", "prodav", "cena", "popust", "porez", "kirija", "grejanj",
        "klima uređaj", "ventilacij", "struj", "vodovod", "kanalizacij", "otpad", "reciklaž",
    )
    if any(key in q for key in health_keys):
        return "zdravlje"
    if any(key in q for key in weather_keys):
        return "vreme_i_klima"
    if any(key in q for key in food_keys):
        return "hrana"
    if any(key in q for key in daily_keys):
        return "svakodnevni_zivot"
    return "dom_i_svakodnevica"


def clean_facts():
    rows = []
    seen = set()
    for category, subcategory, question, answer in _DRAFT_FACTS:
        if question in _FACT_DROP:
            continue
        if question in _FACT_OVERRIDES:
            category, subcategory, question, answer = _FACT_OVERRIDES[question]
        question = question.replace("sigurnosni", "bezbednosni")
        answer = answer.replace("sigurnosni", "bezbednosni")
        if category == "everyday" and subcategory == "vreme":
            subcategory = _infer_everyday_subcategory(question)
        key = norm_key(question)
        if not key or key in seen:
            continue
        seen.add(key)
        rows.append((category, subcategory, question, answer))
    return rows


def _merged_definitions():
    merged = {}
    for table in (WORD_DEFINITIONS, GENERAL_DEFINITIONS):
        for term, definition in table:
            key = norm_key(term)
            current = merged.get(key)
            if current is None or len(definition) > len(current[1]):
                merged[key] = (term, definition)
    return list(merged.values())


def add_conversation(collector):
    rows = [
        ("Zdravo", "Zdravo! Kako mogu da pomognem?"),
        ("Zdravo!", "Zdravo! Kako mogu da pomognem?"),
        ("Ćao", "Ćao! Kako mogu da pomognem?"),
        ("Dobro jutro", "Dobro jutro! Kako mogu da pomognem?"),
        ("Dobar dan", "Dobar dan! Kako mogu da pomognem?"),
        ("Dobro veče", "Dobro veče! Kako mogu da pomognem?"),
        ("Kako si?", "Dobro sam, hvala što pitaš. Kako si ti?"),
        ("Zdravo, kako si?", "Zdravo! Dobro sam, hvala što pitaš. Kako si ti?"),
        ("Kako ide?", "Ide dobro, hvala. Kako mogu da pomognem?"),
        ("Šta ima?", "Evo, tu sam i spreman da pomognem. Šta ti treba?"),
        ("Ko si ti?", "Ja sam Lyra, AI asistent. Mogu da odgovaram na pitanja i pomažem u različitim zadacima."),
        ("Kako se zoveš?", "Zovem se Lyra. Ja sam AI asistent."),
        ("Šta možeš da radiš?", "Mogu da odgovaram na pitanja, objašnjavam pojmove, pomažem sa pisanjem i matematikom i razgovaram na srpskom i engleskom."),
        ("Čime možeš da mi pomogneš?", "Mogu da ti pomognem sa pitanjima, učenjem, pisanjem, računanjem, prevođenjem i svakodnevnim savetima."),
        ("Da li govoriš srpski?", "Da, govorim srpski i mogu da odgovaram na srpskom jeziku."),
        ("Da li razumeš engleski?", "Da, razumem engleski i mogu da razgovaram na engleskom."),
        ("Da li si čovek?", "Ne, ja sam AI asistent. Ne posedujem ljudsko telo ni lična osećanja."),
        ("Da li si AI?", "Da, ja sam Lyra, AI asistent zasnovan na jezičkom modelu."),
        ("Da li imaš osećanja?", "Nemam prava ljudska osećanja, ali mogu da prepoznam i uzmem u obzir osećanja u razgovoru."),
        ("Da li možeš da učiš?", "Ne učim trajno iz razgovora. Mogu da koristim podatke iz našeg razgovora dok traje."),
        ("Da li imaš pristup internetu?", "Nemam direktan pristup internetu, pa ne mogu da proverim najnovije informacije u realnom vremenu."),
        ("Hvala", "Nema na čemu!"),
        ("Hvala ti", "Nema na čemu! Javi se ako ti još nešto treba."),
        ("Hvala puno", "Nema na čemu! Drago mi je da sam pomogao."),
        ("Nema na čemu", "Nema problema. Tu sam ako ti još nešto treba."),
        ("Izvinite", "Nema problema. Kako mogu da pomognem?"),
        ("Žao mi je", "U redu je. Kako mogu da pomognem?"),
        ("Molim", "Izvoli, slušam."),
        ("Doviđenja", "Doviđenja! Lep dan ti želim."),
        ("Vidimo se", "Vidimo se! Prijatan dan."),
        ("Laku noć", "Laku noć! Lepo spavaj."),
        ("Nisam razumeo", "Nema problema. Možeš li da ponoviš ili preformulišeš pitanje?"),
        ("Možeš li da ponoviš?", "Naravno. Reci mi šta tačno želiš da ponovim."),
        ("Govori polako, molim.", "Naravno. Objasniću korak po korak."),
        ("Objasni mi jednostavno.", "Naravno. Reci mi koju temu želiš da objasnim jednostavnim rečima."),
        ("Pomozi mi", "Naravno. Šta tačno treba da uradimo?"),
        ("Možeš li da mi pomogneš?", "Naravno. Reci mi šta ti je potrebno."),
        ("Imam pitanje", "Postavi pitanje, rado ću odgovoriti."),
        ("Imam problem", "Reci mi šta se dešava i šta si do sada probao, pa ćemo zajedno naći rešenje."),
        ("Napiši kratak pozdrav.", "Zdravo! Nadam se da ti je dan lep."),
        ("Napiši kratku poruku dobrodošlice.", "Dobrodošli! Drago nam je što ste tu."),
        ("Navedi tri voća.", "Jabuka, kruška i jagoda."),
        ("Navedi tri glavna grada.", "Beograd, Pariz i Tokio."),
        ("Nabroj tri boje.", "Crvena, plava i zelena."),
        ("Navedi tri životinje.", "Pas, mačka i slon."),
        ("Navedi tri dana u nedelji.", "Ponedeljak, utorak i sreda."),
        ("Navedi tri meseca u godini.", "Januar, februar i mart."),
        ("Šta je dobar savet za učenje?", "Uči u kratkim blokovima, pravi pauze i ponavljaj gradivo kroz vreme."),
        ("Kako da se organizujem?", "Napravi kratku listu zadataka, odredi prioritete i podeli posao na manje korake."),
        ("Kako da počnem dan?", "Ustani u isto vreme, popij vodu, napravi kratak plan i počni od najvažnijeg zadatka."),
        ("Kako da se smirim kad sam nervozan?", "Udahni polako, izađi na svež vazduh ako možeš i podeli problem sa nekim kome veruješ."),
        ("Kako da naučim srpski?", "Vežbaj kratke razgovore svaki dan, uči nove reči u kontekstu i čitaj jednostavne tekstove."),
        ("Kako da naučim engleski?", "Čitaj i slušaj svaki dan, vežbaj govor naglas i ponavljaj najčešće rečenice."),
        ("Kako da napišem formalan mejl?", "Započni jasnim naslovom i pozdravom, ukratko napiši razlog pisanja i završi pristojnim pozdravom i potpisom."),
        ("Kako da napišem kratak sažetak?", "Izdvoji glavnu ideju, najvažnije činjenice i zaključak, pa ih sastavi u nekoliko jasnih rečenica."),
        ("Šta treba da radim ako ne znam odgovor?", "Priznaj da ne znaš i predloži kako da proveriš informaciju ili gde da potražiš pomoć."),
        ("Kako da postavim dobro pitanje?", "Napiši šta želiš da saznaš, dodaj bitne detalje i navedi šta si već pokušao."),
        ("Objasni šta je veštačka inteligencija.", "Veštačka inteligencija je oblast računarstva koja razvija programe sposobne da rešavaju zadatke, prepoznaju obrasce i donose odluke."),
        ("Šta je jezički model?", "Jezički model je računarski model koji predviđa sledeći deo teksta na osnovu prethodnog teksta."),
        ("Kako radi internet?", "Internet povezuje računare širom sveta i omogućava im da razmenjuju podatke pomoću zajedničkih mrežnih protokola."),
        ("Šta je programiranje?", "Programiranje je pisanje uputstava koje računar izvršava da bi rešio određeni zadatak."),
        ("Šta je matematika?", "Matematika je nauka o brojevima, oblicima, količinama i odnosima."),
        ("Zašto je važno učiti?", "Učenje razvija znanje, veštine i sposobnost da razumeš svet i rešavaš nove probleme."),
        ("Daj mi savet za dobar san.", "Pokušaj da spavaš u isto vreme, izbegavaj ekrane pred spavanje i drži sobu tihu i mračnu."),
        ("Kako da pijem više vode?", "Nosi flašu vode sa sobom i popij čašu vode uz svaki obrok."),
        ("Kako da budem produktivniji?", "Fokusiraj se na jedan važan zadatak odjednom, ukloni ometanja i napravi kratke pauze."),
        ("Kako da se nosim sa greškom?", "Priznaj grešku, proveri šta je pošlo naopako i zapiši šta ćeš sledeći put uraditi drugačije."),
        ("Kako da započnem razgovor?", "Počni jednostavnim pozdravom i pitanjem o osobi ili temi koja vas oboje zanima."),
        ("Kako da se zahvalim nekome?", "Reci jednostavno: Hvala ti, zaista cenim to što si uradio."),
        ("Kako da se izvinim?", "Reci jasno šta je bio problem, preuzmi odgovornost i predloži kako da ispraviš stvar."),
        ("Kako da napišem kratku priču?", "Zamisli lika, problem i događaj koji menja situaciju, pa ispričaj priču u nekoliko jasnih scena."),
        ("Kako da opišem osobu?", "Navedi kako izgleda, kako se ponaša i šta je po čemu posebna, koristeći konkretne detalje."),
        ("Kako da uporedim dve stvari?", "Navedi sličnosti i razlike, pa ih uporedi po istim kriterijumima."),
        ("Kako da izračunam procenat?", "Podeli procenat sa 100 i pomnoži sa osnovnim brojem. Na primer, 20% od 50 je 0,2 × 50 = 10."),
        ("Kako da pretvorim metre u centimetre?", "Pomnoži broj metara sa 100, jer jedan metar ima 100 centimetara."),
        ("Koliko je 2 + 2?", "2 + 2 = 4."),
        ("Koliko je 10 × 10?", "10 × 10 = 100."),
        ("Šta je glavni grad Francuske?", "Glavni grad Francuske je Pariz."),
        ("Kada je Jutjub nastao?", "Jutjub je osnovan 14. februara 2005, a javno je pokrenut 15. decembra 2005."),
        ("Kada je YouTube osnovan?", "YouTube je osnovan 14. februara 2005. godine."),
        ("Kada je Google osnovan?", "Google je osnovan 4. septembra 1998. godine."),
        ("Da li možeš da mi kažeš nešto o sebi?", "Ja sam Lyra, mali jezički model za razgovor i pomoć na srpskom i engleskom jeziku."),
        ("Kako da te koristim?", "Postavi pitanje ili napiši zadatak na srpskom ili engleskom, a ja ću pokušati da odgovorim kratko i jasno."),
        ("Šta ako pogrešiš?", "Ako primetiš grešku, reci mi i proverićemo zajedno. Važno je da odgovor bude tačan."),
        ("Možeš li da mi daš primer?", "Naravno, samo reci za koju temu ti treba primer."),
        ("Prevedi \"Good morning\" na srpski.", "Dobro jutro."),
        ("Prevedi \"Hvala\" na engleski.", "Thank you."),
        ("Kako se kaže \"prijatelj\" na engleskom?", "Prijatelj na engleskom je friend."),
        ("Kako se kaže \"friend\" na srpskom?", "Friend na srpskom je prijatelj."),
        ("Napiši brojeve od 1 do 5.", "1, 2, 3, 4, 5."),
        ("Nabroj dane u nedelji.", "Ponedeljak, utorak, sreda, četvrtak, petak, subota, nedelja."),
        ("Nabroj mesece u godini.", "Januar, februar, mart, april, maj, jun, jul, avgust, septembar, oktobar, novembar, decembar."),
        ("Navedi četiri godišnja doba.", "Proleće, leto, jesen i zima."),
        ("Šta je 10% od 200?", "10% od 200 je 20."),
        ("Koliko minuta ima jedan sat?", "Jedan sat ima 60 minuta."),
        ("Koliko dana ima nedelja?", "Nedelja ima 7 dana."),
        ("Koliko meseci ima godina?", "Godina ima 12 meseci."),
        ("Koliko sekundi ima jedan minut?", "Jedan minut ima 60 sekundi."),
        ("Kako se piše \"čovek\"?", "Reč se piše: čovek."),
        ("Kako se piše \"učitelj\"?", "Reč se piše: učitelj."),
        ("Kako se piše \"đak\"?", "Reč se piše: đak."),
        ("Kako se piše \"šuma\"?", "Reč se piše: šuma."),
        ("Kako se piše \"žaba\"?", "Reč se piše: žaba."),
        ("Da li se piše \"ćao\" ili \"cao\"?", "Pravilno se piše: ćao."),
        ("Zašto je važno da budem pristojan?", "Pristojnost olakšava razgovor i pokazuje poštovanje prema drugima."),
        ("Kako da postavim cilj?", "Odaberi jasan cilj, odredi rok i podeli ga na male korake koje možeš da meriš."),
        ("Kako da prestanem da odlažem?", "Počni od najmanjeg koraka, radi samo pet minuta i ukloni ometanja."),
        ("Kako da se pripremim za test?", "Napravi plan ponavljanja, vežbaj pitanja i proveri šta još ne razumeš."),
        ("Kako da popravim lošu naviku?", "Zameni je manjom dobrom navikom i prati napredak svaki dan."),
        ("Kako da budem ljubazniji?", "Slušaj pažljivo, zahvali se i pokušaj da razumeš tuđu situaciju."),
        ("Kako da rešim nesporazum?", "Razgovaraj mirno, pitaj šta druga osoba misli i ponovi svoje razumevanje."),
        ("Daj mi primer dobre poruke za rođendan.", "Srećan rođendan! Želim ti puno zdravlja, sreće i uspeha u godini koja dolazi."),
        ("Daj mi primer poruke za dobro jutro.", "Dobro jutro! Želim ti prijatan i uspešan dan."),
        ("Daj mi primer poruke podrške.", "Tu sam za tebe. Ako želiš, možemo zajedno da prođemo kroz problem."),
        ("Šta je dobra komunikacija?", "Dobra komunikacija znači jasno govoriti, pažljivo slušati i proveriti da li se razumemo."),
        ("Šta je timski rad?", "Timski rad je zajedničko rešavanje zadatka uz jasnu podelu posla i međusobno poštovanje."),
    ]
    collector.fill("conversation", len(rows), rows, "razgovor")


def add_clean_facts(collector):
    for category, subcategory, question, answer in clean_facts():
        collector.add(category, question, answer, subcategory)


def add_definitions(collector):
    for term, definition in _merged_definitions():
        definition = sentence(definition)
        plural = term in {"vrata", "vlakna", "olimpijske igre", "vatrogasci"} or definition.casefold().startswith(term.casefold() + " su ")
        if plural:
            collector.add("language", f"Šta su {term}?", definition, "definicije")
            collector.add("language", f"Šta znače {term}?", definition, "definicije")
        else:
            collector.add("language", f"Šta je {term}?", definition, "definicije")
            collector.add("language", f"Šta znači {term}?", definition, "definicije")
        collector.add("language", f"Objasni ukratko pojam \"{term}\".", definition, "definicije")


def add_countries(collector):
    for nominative, genitive, capital, continent, locative, plural in COUNTRIES:
        collector.add("geography", f"Koji je glavni grad {genitive}?", f"Glavni grad {genitive} je {capital}.", "glavni_gradovi")
        collector.add("geography", f"Kako se zove glavni grad {genitive}?", f"Glavni grad {genitive} zove se {capital}.", "glavni_gradovi")
        collector.add("geography", f"Koji grad je glavni grad {genitive}?", f"{capital} je glavni grad {genitive}.", "glavni_gradovi")
        collector.add("geography", f"Glavni grad koje države je {capital}?", f"{capital} je glavni grad {genitive}.", "glavni_gradovi")
        collector.add("geography", f"Koja država ima glavni grad {capital}?", f"{nominative} ima glavni grad {capital}.", "glavni_gradovi")
        verb = "nalaze" if plural else "nalazi"
        collector.add("geography", f"Na kom kontinentu se {verb} {nominative}?", f"{nominative} se {verb} {locative}.", "kontinenti")


def add_planets(collector):
    ordinals = ["prva", "druga", "treća", "četvrta", "peta", "šesta", "sedma", "osma"]
    planet_locative = {
        "Merkur": "Merkuru", "Venera": "Veneri", "Zemlja": "Zemlji", "Mars": "Marsu",
        "Jupiter": "Jupiteru", "Saturn": "Saturnu", "Uran": "Uranu", "Neptun": "Neptunu",
    }
    descriptions = {
        "Merkur": ("Koja planeta je najmanja i najbliža Suncu?", "Merkur je najmanja planeta i najbliža Suncu."),
        "Venera": ("Koja planeta je najtoplija?", "Venera je najtoplija planeta."),
        "Zemlja": ("Koja planeta je naš dom?", "Zemlja je naš dom."),
        "Mars": ("Koja planeta se naziva crvenom planetom?", "Mars se naziva crvenom planetom."),
        "Jupiter": ("Koja je najveća planeta u Sunčevom sistemu?", "Jupiter je najveća planeta u Sunčevom sistemu."),
        "Saturn": ("Koja je druga najveća planeta?", "Saturn je druga najveća planeta."),
        "Uran": ("Koja planeta je ledeni džin?", "Uran je ledeni džin."),
        "Neptun": ("Koja je najudaljenija planeta od Sunca?", "Neptun je najudaljenija planeta od Sunca."),
    }
    for name, order, description, fact in PLANETS:
        ordinal = ordinals[order - 1]
        collector.add("science", f"Koja planeta je {ordinal} po redu od Sunca?", f"{name} je {ordinal} planeta od Sunca.", "planete")
        if name in descriptions:
            question, answer = descriptions[name]
            collector.add("science", question, answer, "planete")
        fact_text = fact[:1].upper() + fact[1:]
        collector.add("science", f"Šta je poznato o planeti {planet_locative.get(name, name)}?", f"{name} je {ordinal} planeta od Sunca. {name} je {description}. {sentence(fact_text)}", "planete")


def add_elements(collector):
    for name, symbol, number in ELEMENTS:
        name_lower = name.lower()
        collector.add("science", f"Koji je hemijski simbol za {name_lower}?", f"Hemijski simbol za {name_lower} je {symbol}.", "elementi")
        collector.add("science", f"Koji hemijski element ima simbol {symbol}?", f"Hemijski element sa simbolom {symbol} je {name_lower}.", "elementi")
        collector.add("science", f"Koji je atomski broj za {name_lower}?", f"Atomski broj za {name_lower} je {number}.", "elementi")
        collector.add("science", f"Koji hemijski element ima atomski broj {number}?", f"Hemijski element sa atomskim brojem {number} je {name_lower}.", "elementi")


def add_animals(collector):
    habitats = {
        "pas": "ljudska naselja",
        "mačka": "ljudska naselja",
        "konj": "farme i pašnjaci",
        "krava": "farme i pašnjaci",
        "ovca": "pašnjaci",
        "koza": "brdski pašnjaci",
        "svinja": "farme",
    }
    locatives = {
        "ljudska naselja": "ljudskim naseljima",
        "afričke savane": "afričkim savanama",
        "šume Azije": "šumama Azije",
        "Afrika i Azija": "Africi i Aziji",
        "šume i planine": "šumama i planinama",
        "šume i livade": "šumama i livadama",
        "šume": "šumama",
        "livade i šume": "livadama i šumama",
        "pećine i šume": "pećinama i šumama",
        "okeani": "okeanima",
        "mora i okeani": "morima i okeanima",
        "afričke šume": "afričkim šumama",
        "pustinje": "pustinjama",
        "farme i pašnjaci": "farmama i pašnjacima",
        "livade i farme": "livadama i farmama",
        "farme": "farmama",
        "pašnjaci": "pašnjacima",
        "brdski pašnjaci": "brdskim pašnjacima",
        "planine": "planinama",
        "planine i livade": "planinama i livadama",
        "gradovi i sela": "gradovima i selima",
        "sela i gradovi": "selima i gradovima",
        "Antarktik i hladna mora": "Antarktiku i hladnim morima",
        "reke i jezera": "rekama i jezerima",
        "vlažna mesta i bare": "vlažnim mestima i barama",
        "kopno i voda": "kopnu i vodi",
        "reke i močvare": "rekama i močvarama",
        "košnice i cvetne livade": "košnicama i cvetnim livadama",
    }
    for animal, animal_class, diet, habitat in ANIMALS:
        animal_cap = animal[0].upper() + animal[1:]
        habitat = habitats.get(animal, habitat)
        diet_answer = {
            "mesožder": f"{animal_cap} je mesožder i hrani se mesom.",
            "biljojed": f"{animal_cap} je biljojed i hrani se biljkama.",
            "svaštojed": f"{animal_cap} je svaštojed i hrani se i biljkama i mesom.",
        }.get(diet, f"{animal_cap} je {diet}.")
        collector.add("science", f"Kojoj grupi životinja pripada {animal}?", f"{animal_cap} je {animal_class}.", "životinje")
        collector.add("science", f"Čime se hrani {animal}?", diet_answer, "životinje")
        collector.add("science", f"Gde živi {animal}?", f"{animal_cap} živi u {locatives.get(habitat, habitat)}.", "životinje")


def add_calendar(collector):
    day_ordinals = ["prvi", "drugi", "treći", "četvrti", "peti", "šesti", "sedmi"]
    day_genitive = ["ponedeljka", "utorka", "srede", "četvrtka", "petka", "subote", "nedelje"]
    month_ordinals = [
        "prvi", "drugi", "treći", "četvrti", "peti", "šesti",
        "sedmi", "osmi", "deveti", "deseti", "jedanaesti", "dvanaesti",
    ]
    month_genitive = [
        "januara", "februara", "marta", "aprila", "maja", "juna",
        "jula", "avgusta", "septembra", "oktobra", "novembra", "decembra",
    ]
    season_adjectives = {
        "zima": "zimski",
        "proleće": "prolećni",
        "leto": "letnji",
        "jesen": "jesenji",
    }
    for index, day in enumerate(DAYS):
        nxt = DAYS[(index + 1) % len(DAYS)]
        prev = DAYS[(index - 1) % len(DAYS)]
        collector.add("everyday", f"Koji dan dolazi posle {day_genitive[index]}?", f"Posle {day_genitive[index]} dolazi {nxt}.", "kalendar")
        collector.add("everyday", f"Koji dan dolazi pre {day_genitive[index]}?", f"Pre {day_genitive[index]} dolazi {prev}.", "kalendar")
        collector.add("everyday", f"Koji dan u nedelji je {day}?", f"{day.capitalize()} je {day_ordinals[index]} dan u nedelji.", "kalendar")
    for index, (month, days, season) in enumerate(MONTHS):
        nxt = MONTHS[(index + 1) % len(MONTHS)][0]
        prev = MONTHS[(index - 1) % len(MONTHS)][0]
        collector.add("everyday", f"Koji mesec dolazi posle {month_genitive[index]}?", f"Posle {month_genitive[index]} dolazi {nxt}.", "kalendar")
        collector.add("everyday", f"Koji mesec dolazi pre {month_genitive[index]}?", f"Pre {month_genitive[index]} dolazi {prev}.", "kalendar")
        if month == "februar":
            answer = "Februar obično ima 28 dana, a u prestupnoj godini 29."
        else:
            answer = f"Mesec {month} ima {serbian_count(days, 'dan', 'dana', 'dana')}."
        collector.add("everyday", f"Koliko dana ima mesec {month}?", answer, "kalendar")
        collector.add("everyday", f"Koji mesec u godini je {month}?", f"{month.capitalize()} je {month_ordinals[index]} mesec u godini.", "kalendar")
        collector.add("everyday", f"U kom godišnjem dobu je mesec {month}?", f"Mesec {month} je {season_adjectives[season]} mesec.", "kalendar")


def add_translations(collector):
    sr_counts = Counter(sr for _, sr in TRANSLATIONS)
    for en, sr in TRANSLATIONS:
        en_clean = en.strip().rstrip("?!.")
        sr_clean = sr.strip().rstrip("?!.")
        collector.add("language", f"Kako se na srpskom kaže \"{en_clean}\"?", f"Na srpskom se \"{en_clean}\" kaže \"{sr}\".", "prevod")
        collector.add("language", f"Prevedi na srpski: {en}", f"Na srpskom: {sentence(sr)}", "prevod")
        if sr_counts[sr] == 1:
            collector.add("language", f"Kako se na engleskom kaže \"{sr_clean}\"?", f"Na engleskom se \"{sr_clean}\" kaže \"{en}\".", "prevod")
            collector.add("language", f"Prevedi na engleski: {sr}", f"Na engleskom: {sentence(en)}", "prevod")


def add_synonyms_antonyms(collector):
    for word, synonym in SYNONYMS:
        collector.add("language", f"Koji je sinonim za reč \"{word}\"?", f"Sinonim za reč \"{word}\" je \"{synonym}\".", "sinonimi")
        collector.add("language", f"Koja reč je sinonim za \"{synonym}\"?", f"Sinonim za \"{synonym}\" je \"{word}\".", "sinonimi")
    for word, antonym in ANTONYMS:
        collector.add("language", f"Koji je antonim za reč \"{word}\"?", f"Antonim za reč \"{word}\" je \"{antonym}\".", "antonimi")
        collector.add("language", f"Koja reč je antonim za \"{antonym}\"?", f"Antonim za \"{antonym}\" je \"{word}\".", "antonimi")


SERBIAN_VOWELS = set("aeiou")
SERBIAN_DIGRAPHS = ("dž", "lj", "nj")


def serbian_letters(word):
    text = word.casefold()
    letters = []
    index = 0
    while index < len(text):
        pair = text[index:index + 2]
        if pair in SERBIAN_DIGRAPHS:
            letters.append(pair)
            index += 2
        else:
            letters.append(text[index])
            index += 1
    return letters


def serbian_count(number, one, few, many):
    number = abs(int(number))
    if number % 10 == 1 and number % 100 != 11:
        noun = one
    elif 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        noun = few
    else:
        noun = many
    return f"{number} {noun}"


def fmt_number(value):
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", ",")


def add_spelling_core(collector):
    for word in SPELLING_WORDS:
        letters = serbian_letters(word)
        letter_count = len(letters)
        vowel_count = sum(letter in SERBIAN_VOWELS for letter in letters)
        consonant_count = letter_count - vowel_count
        reversed_word = "".join(reversed(letters))
        if letter_count >= 4:
            position = letter_count // 2 + 1
        else:
            position = min(2, letter_count)
        collector.add("spelling", f"Koliko slova ima reč \"{word}\"?", f"Reč \"{word}\" ima {serbian_count(letter_count, 'slovo', 'slova', 'slova')}.", "dužina")
        collector.add("spelling", f"Koje je prvo slovo reči \"{word}\"?", f"Prvo slovo reči \"{word}\" je \"{letters[0]}\".", "slova")
        collector.add("spelling", f"Koje je poslednje slovo reči \"{word}\"?", f"Poslednje slovo reči \"{word}\" je \"{letters[-1]}\".", "slova")
        collector.add("spelling", f"Koliko samoglasnika ima reč \"{word}\"?", f"Reč \"{word}\" ima {serbian_count(vowel_count, 'samoglasnik', 'samoglasnika', 'samoglasnika')}.", "samoglasnici")
        collector.add("spelling", f"Koliko suglasnika ima reč \"{word}\"?", f"Reč \"{word}\" ima {serbian_count(consonant_count, 'suglasnik', 'suglasnika', 'suglasnika')}.", "suglasnici")
        collector.add("spelling", f"Kako se reč \"{word}\" piše unazad?", f"Reč \"{word}\" unazad se piše \"{reversed_word}\".", "unazad")
        collector.add("spelling", f"Koje slovo je na {position}. mestu u reči \"{word}\"?", f"Na {position}. mestu u reči \"{word}\" je slovo \"{letters[position - 1]}\".", "pozicije")


def add_letter_occurrences(collector):
    for word in SPELLING_WORDS:
        letters = serbian_letters(word)
        seen = []
        for letter in letters:
            if letter not in seen:
                seen.append(letter)
        for letter in seen:
            count = letters.count(letter)
            collector.add(
                "spelling",
                f"Koliko se puta slovo \"{letter}\" pojavljuje u reči \"{word}\"?",
                f"Slovo \"{letter}\" se pojavljuje {serbian_count(count, 'put', 'puta', 'puta')} u reči \"{word}\".",
                "učestalost_slova",
            )


def add_word_comparisons(collector, rng, quota):
    lengths = {word: len(serbian_letters(word)) for word in SPELLING_WORDS}
    added = 0
    used_pairs = set()
    attempts = 0
    max_attempts = max(1000, quota * 20)
    while added < quota and attempts < max_attempts:
        attempts += 1
        first, second = rng.sample(SPELLING_WORDS, 2)
        if lengths[first] == lengths[second]:
            continue
        pair_key = tuple(sorted((first, second)))
        if pair_key in used_pairs:
            continue
        used_pairs.add(pair_key)
        if rng.random() < 0.5:
            first, second = second, first
        big, small = (first, second) if lengths[first] > lengths[second] else (second, first)
        question = f"Koja reč ima više slova: \"{first}\" ili \"{second}\"?"
        answer = f"Reč \"{big}\" ima više slova: {lengths[big]} prema {lengths[small]}."
        if collector.add("spelling", question, answer, "uporedjivanje_reči"):
            added += 1


def _math_add(rng):
    a, b = rng.randint(10, 9999), rng.randint(10, 9999)
    return "sabiranje", f"Koliko je {a} + {b}?", f"{a} + {b} = {a + b}."


def _math_sub(rng):
    b = rng.randint(10, 9999)
    a = b + rng.randint(10, 9999)
    return "oduzimanje", f"Koliko je {a} - {b}?", f"{a} - {b} = {a - b}."


def _math_mul(rng):
    a, b = rng.randint(2, 999), rng.randint(2, 99)
    return "množenje", f"Koliko je {a} × {b}?", f"{a} × {b} = {a * b}."


def _math_div_exact(rng):
    b, quotient = rng.randint(2, 99), rng.randint(2, 999)
    a = b * quotient
    return "deljenje", f"Koliko je {a} podeljeno sa {b}?", f"{a} / {b} = {quotient}."


def _math_div_remainder(rng):
    b = rng.randint(3, 25)
    quotient = rng.randint(2, 99)
    remainder = rng.randint(1, b - 1)
    a = b * quotient + remainder
    question = f"Koliko je {a} podeljeno sa {b}, i koliki je ostatak?"
    answer = f"{a} = {b} × {quotient} + {remainder}, pa je količnik {quotient}, a ostatak {remainder}."
    return "deljenje_sa_ostatkom", question, answer


def _math_percent(rng):
    percent = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    base = rng.randint(2, 200) * 20
    value = base * percent // 100
    return "procenti", f"Koliko je {percent}% od {base}?", f"{percent}% od {base} je {value}."


def _math_fraction(rng):
    denominator = rng.choice([2, 3, 4, 5, 6, 8, 10])
    numerator = rng.randint(1, denominator - 1)
    multiplier = rng.randint(2, 50)
    base = denominator * multiplier
    value = numerator * multiplier
    return "razlomci", f"Koliko je {numerator}/{denominator} od {base}?", f"{numerator}/{denominator} od {base} je {value}."


def _math_compare(rng):
    if rng.random() < 0.35:
        a = round(rng.uniform(0.1, 99.9), 2)
        b = round(rng.uniform(0.1, 99.9), 2)
        if a == b:
            b = round(b + 0.5, 2)
        a_text, b_text = fmt_number(a), fmt_number(b)
    else:
        a, b = rng.randint(1, 9999), rng.randint(1, 9999)
        if a == b:
            b += 1
        a_text, b_text = str(a), str(b)
    big, small = (a_text, b_text) if a > b else (b_text, a_text)
    return "poređenje", f"Šta je veće, {a_text} ili {b_text}?", f"{big} je veće od {small}."


def _math_missing_add(rng):
    a, x = rng.randint(10, 500), rng.randint(10, 500)
    total = a + x
    return "nepoznat_broj", f"Koji broj treba dodati broju {a} da bi se dobio {total}?", f"{total} - {a} = {x}, pa treba dodati {x}."


def _math_missing_sub(rng):
    a, x = rng.randint(10, 500), rng.randint(10, 500)
    total = a + x
    return "nepoznat_broj", f"Koji broj treba oduzeti od {total} da bi se dobio {a}?", f"{total} - {a} = {x}, pa treba oduzeti {x}."


def _math_chain(rng):
    a, b = rng.randint(10, 500), rng.randint(10, 500)
    c = rng.randint(1, a + b - 1)
    return "više_operacija", f"Koliko je {a} + {b} - {c}?", f"{a} + {b} - {c} = {a + b - c}."


def _math_parentheses(rng):
    a, b, c = rng.randint(2, 99), rng.randint(2, 99), rng.randint(2, 20)
    return "više_operacija", f"Koliko je ({a} + {b}) × {c}?", f"({a} + {b}) × {c} = {a + b} × {c} = {(a + b) * c}."


def _math_square(rng):
    n = rng.randint(2, 50)
    return "kvadrati", f"Koliko je {n}²?", f"{n}² = {n * n}."


def _math_sqrt(rng):
    root = rng.randint(2, 30)
    number = root * root
    return "koreni", f"Koliki je kvadratni koren broja {number}?", f"Kvadratni koren broja {number} je {root}, jer {root}² = {number}."


def _math_time_add(rng):
    hour = rng.randint(0, 23)
    minute = rng.choice(range(0, 60, 5))
    added = rng.choice([10, 15, 20, 25, 30, 40, 45, 50, 60, 75, 90])
    total_minutes = (hour * 60 + minute + added) % (24 * 60)
    new_hour, new_minute = divmod(total_minutes, 60)
    question = f"Koliko je sati {added} minuta posle {hour:02d}:{minute:02d}?"
    answer = f"{hour:02d}:{minute:02d} + {added} minuta = {new_hour:02d}:{new_minute:02d}."
    return "vreme", question, answer


def _math_time_between(rng):
    hour = rng.randint(0, 18)
    minute = rng.choice(range(0, 60, 5))
    start_total = hour * 60 + minute
    max_duration = min(300, 24 * 60 - start_total - 5)
    duration = rng.randint(15, max(15, max_duration))
    end_total = start_total + duration
    end_hour, end_minute = divmod(end_total, 60)
    hours, minutes = divmod(duration, 60)
    question = f"Koliko traje putovanje od {hour:02d}:{minute:02d} do {end_hour:02d}:{end_minute:02d}?"
    if hours and minutes:
        answer = f"Razlika je {duration} minuta, odnosno {hours} h i {minutes} min."
    elif hours:
        answer = f"Razlika je {duration} minuta, odnosno {hours} h."
    else:
        answer = f"Razlika je {duration} minuta."
    return "vreme", question, answer


def _math_money_change(rng):
    price = rng.randint(50, 5000)
    paid = price + rng.randint(10, 2000)
    question = f"Proizvod košta {serbian_count(price, 'dinar', 'dinara', 'dinara')}. Kupac je platio {serbian_count(paid, 'dinar', 'dinara', 'dinara')}. Koliko mu treba vratiti kusura?"
    answer = f"{paid} - {price} = {serbian_count(paid - price, 'dinar', 'dinara', 'dinara')}."
    return "novac", question, answer


def _math_money_total(rng):
    count = rng.randint(2, 20)
    price = rng.randint(50, 1500)
    total = count * price
    question = f"Koliko košta {serbian_count(count, 'komad', 'komada', 'komada')} ako jedan komad košta {serbian_count(price, 'dinar', 'dinara', 'dinara')}?"
    answer = f"{count} × {price} = {serbian_count(total, 'dinar', 'dinara', 'dinara')}."
    return "novac", question, answer


def _math_rectangle(rng):
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    if rng.random() < 0.5:
        question = f"Pravougaonik ima stranice {a} cm i {b} cm. Koliki je obim?"
        answer = f"Obim je 2 × ({a} + {b}) = {2 * (a + b)} cm."
    else:
        question = f"Pravougaonik ima stranice {a} cm i {b} cm. Kolika je površina?"
        answer = f"Površina je {a} × {b} = {a * b} cm²."
    return "geometrija", question, answer


def _math_square_geometry(rng):
    side = rng.randint(2, 50)
    if rng.random() < 0.5:
        question = f"Kvadrat ima stranicu {side} cm. Koliki je obim?"
        answer = f"Obim je 4 × {side} = {4 * side} cm."
    else:
        question = f"Kvadrat ima stranicu {side} cm. Kolika je površina?"
        answer = f"Površina je {side} × {side} = {side * side} cm²."
    return "geometrija", question, answer


def _math_triangle(rng):
    a, b = rng.randint(2, 30), rng.randint(2, 30)
    c = rng.randint(abs(a - b) + 1, a + b - 1)
    question = f"Trougao ima stranice {a} cm, {b} cm i {c} cm. Koliki je obim?"
    answer = f"Obim je {a} + {b} + {c} = {a + b + c} cm."
    return "geometrija", question, answer


def _math_average(rng):
    count = rng.randint(2, 5)
    base = rng.randint(5, 40)
    numbers = [base + rng.randint(-3, 3) for _ in range(count)]
    remainder = sum(numbers) % count
    numbers[-1] += (count - remainder) % count
    total = sum(numbers)
    average = total // count
    question = f"Kolika je prosečna vrednost brojeva {', '.join(map(str, numbers))}?"
    answer = f"Zbir je {total}, pa je prosek {total} / {count} = {average}."
    return "prosek", question, answer


def _math_conversion(rng):
    kind = rng.randrange(7)
    if kind == 0:
        meters = rng.randint(1, 100)
        question = f"Koliko centimetara ima {serbian_count(meters, 'metar', 'metra', 'metara')}?"
        answer = f"{serbian_count(meters, 'metar', 'metra', 'metara')} ima {meters * 100} centimetara."
    elif kind == 1:
        km = rng.randint(1, 50)
        question = f"Koliko metara ima {serbian_count(km, 'kilometar', 'kilometra', 'kilometara')}?"
        answer = f"{serbian_count(km, 'kilometar', 'kilometra', 'kilometara')} ima {km * 1000} metara."
    elif kind == 2:
        kg = rng.randint(1, 50)
        question = f"Koliko grama ima {serbian_count(kg, 'kilogram', 'kilograma', 'kilograma')}?"
        answer = f"{serbian_count(kg, 'kilogram', 'kilograma', 'kilograma')} ima {kg * 1000} grama."
    elif kind == 3:
        liters = rng.randint(1, 50)
        question = f"Koliko mililitara ima {serbian_count(liters, 'litar', 'litra', 'litara')}?"
        answer = f"{serbian_count(liters, 'litar', 'litra', 'litara')} ima {liters * 1000} mililitara."
    elif kind == 4:
        hours = rng.randint(1, 24)
        question = f"Koliko minuta ima {serbian_count(hours, 'sat', 'sata', 'sati')}?"
        answer = f"{serbian_count(hours, 'sat', 'sata', 'sati')} ima {hours * 60} minuta."
    elif kind == 5:
        minutes = rng.randint(1, 60)
        question = f"Koliko sekundi ima {serbian_count(minutes, 'minut', 'minuta', 'minuta')}?"
        answer = f"{serbian_count(minutes, 'minut', 'minuta', 'minuta')} ima {minutes * 60} sekundi."
    else:
        weeks = rng.randint(1, 52)
        question = f"Koliko dana ima {serbian_count(weeks, 'nedelja', 'nedelje', 'nedelja')}?"
        answer = f"{serbian_count(weeks, 'nedelja', 'nedelje', 'nedelja')} ima {serbian_count(weeks * 7, 'dan', 'dana', 'dana')}."
    return "jedinice", question, answer


_WORD_NOUNS = [
    ("jabuka", "jabuke", "jabuka"),
    ("olovka", "olovke", "olovaka"),
    ("knjiga", "knjige", "knjiga"),
]


def _math_word_add(rng):
    one, few, many = rng.choice(_WORD_NOUNS)
    a, b = rng.randint(3, 200), rng.randint(3, 200)
    question = f"U kutiji je {serbian_count(a, one, few, many)}. Dodato je još {serbian_count(b, one, few, many)}. Koliko je sada {many} u kutiji?"
    answer = f"{a} + {b} = {serbian_count(a + b, one, few, many)}."
    return "zadaci", question, answer


def _math_word_sub(rng):
    one, few, many = rng.choice(_WORD_NOUNS)
    total = rng.randint(20, 500)
    taken = rng.randint(2, total - 2)
    question = f"Na polici je {serbian_count(total, one, few, many)}. Skinuto je {serbian_count(taken, one, few, many)}. Koliko je {many} ostalo?"
    answer = f"{total} - {taken} = {serbian_count(total - taken, one, few, many)}."
    return "zadaci", question, answer


def _math_word_mul(rng):
    boxes = rng.randint(2, 20)
    per_box = rng.randint(2, 50)
    total = boxes * per_box
    question = f"U {serbian_count(boxes, 'kutiju', 'kutije', 'kutija')} je stavljeno po {serbian_count(per_box, 'jabuku', 'jabuke', 'jabuka')}. Koliko je ukupno jabuka?"
    answer = f"{boxes} × {per_box} = {serbian_count(total, 'jabuka', 'jabuke', 'jabuka')}."
    return "zadaci", question, answer


def _math_word_speed(rng):
    speed = rng.randint(10, 120)
    hours = rng.randint(1, 10)
    question = f"Auto se kreće brzinom od {speed} km/h tokom {serbian_count(hours, 'sat', 'sata', 'sati')}. Koliko kilometara pređe?"
    answer = f"{speed} × {hours} = {speed * hours} km."
    return "zadaci", question, answer


def _math_word_remaining(rng):
    total = rng.randint(20, 200)
    left = rng.randint(2, total - 2)
    question = f"Od {total} učenika, {left} ih je ostalo u učionici. Koliko je učenika otišlo?"
    answer = f"{total} - {left} = {serbian_count(total - left, 'učenik', 'učenika', 'učenika')}."
    return "zadaci", question, answer


def _math_word_temperature(rng):
    temperature = rng.randint(-10, 30)
    rise = rng.randint(2, 15)
    question = f"Temperatura je bila {temperature} °C i porasla je za {rise} °C. Kolika je sada temperatura?"
    answer = f"{temperature} + {rise} = {temperature + rise} °C."
    return "zadaci", question, answer


def _math_word_parking(rng):
    initial = rng.randint(20, 200)
    left = rng.randint(2, initial - 2)
    arrived = rng.randint(2, 50)
    result = initial - left + arrived
    question = f"Na parkingu je bilo {serbian_count(initial, 'automobil', 'automobila', 'automobila')}. Otišlo je {serbian_count(left, 'automobil', 'automobila', 'automobila')}, a došlo je {serbian_count(arrived, 'automobil', 'automobila', 'automobila')}. Koliko automobila je sada?"
    answer = f"{initial} - {left} + {arrived} = {serbian_count(result, 'automobil', 'automobila', 'automobila')}."
    return "zadaci", question, answer


def _math_word_books(rng):
    per_day = rng.choice([2, 4, 5, 10])
    total = rng.randint(5, 50) * per_day
    question = f"Knjiga ima {serbian_count(total, 'stranicu', 'stranice', 'stranica')}. Ana čita {serbian_count(per_day, 'stranicu', 'stranice', 'stranica')} dnevno. Za koliko dana će je pročitati?"
    answer = f"{total} / {per_day} = {serbian_count(total // per_day, 'dan', 'dana', 'dana')}."
    return "zadaci", question, answer


MATH_GENERATORS = [
    _math_add,
    _math_sub,
    _math_mul,
    _math_div_exact,
    _math_div_remainder,
    _math_percent,
    _math_fraction,
    _math_compare,
    _math_missing_add,
    _math_missing_sub,
    _math_chain,
    _math_parentheses,
    _math_square,
    _math_sqrt,
    _math_time_add,
    _math_time_between,
    _math_money_change,
    _math_money_total,
    _math_rectangle,
    _math_square_geometry,
    _math_triangle,
    _math_average,
    _math_conversion,
    _math_word_add,
    _math_word_sub,
    _math_word_mul,
    _math_word_speed,
    _math_word_remaining,
    _math_word_temperature,
    _math_word_parking,
    _math_word_books,
]


def add_math(collector, rng, quota):
    added = 0
    attempts = 0
    max_attempts = max(2000, quota * 30)
    while added < quota and attempts < max_attempts:
        attempts += 1
        generator = rng.choice(MATH_GENERATORS)
        subcategory, question, answer = generator(rng)
        if collector.add("math", question, answer, subcategory):
            added += 1
    fallback = 10000
    while added < quota:
        fallback += 1
        a, b = fallback, fallback + 17
        if collector.add("math", f"Koliko je {a} + {b}?", f"{a} + {b} = {a + b}.", "sabiranje"):
            added += 1
    return added


WORD_COMPARISON_QUOTA = 3000


def build_rows(seed=1337, target=TARGET_ROWS):
    if target < 1:
        raise ValueError("target must be positive")
    rng = random.Random(seed)
    collector = Collector(target=target)

    add_conversation(collector)
    add_clean_facts(collector)
    add_definitions(collector)
    add_countries(collector)
    add_planets(collector)
    add_elements(collector)
    add_animals(collector)
    add_calendar(collector)
    add_translations(collector)
    add_synonyms_antonyms(collector)
    add_spelling_core(collector)
    add_letter_occurrences(collector)

    remaining = target - len(collector.rows)
    if remaining <= 0:
        rows = collector.rows[:target]
        rng.shuffle(rows)
        return rows

    comparison_quota = min(WORD_COMPARISON_QUOTA, max(0, remaining - 3000))
    if comparison_quota:
        add_word_comparisons(collector, rng, comparison_quota)

    math_quota = target - len(collector.rows)
    if math_quota > 0:
        add_math(collector, rng, math_quota)

    if len(collector.rows) < target:
        add_word_comparisons(collector, rng, target - len(collector.rows))
    if len(collector.rows) < target:
        add_math(collector, rng, target - len(collector.rows))
    if len(collector.rows) != target:
        raise RuntimeError(f"built {len(collector.rows)} rows, expected {target}")

    rows = list(collector.rows)
    rng.shuffle(rows)
    return rows


def write_corpus(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def corpus_stats(rows):
    categories = Counter(row["category"] for row in rows)
    subcategories = Counter((row["category"], row.get("subcategory", "")) for row in rows)
    q_words = [len(row["question"].split()) for row in rows]
    a_words = [len(row["answer"].split()) for row in rows]
    return {
        "rows": len(rows),
        "categories": dict(categories.most_common()),
        "subcategories": {f"{cat}/{sub}": count for (cat, sub), count in subcategories.most_common()},
        "avg_question_words": round(statistics.mean(q_words), 2) if q_words else 0,
        "avg_answer_words": round(statistics.mean(a_words), 2) if a_words else 0,
        "median_answer_words": statistics.median(a_words) if a_words else 0,
        "unique_questions": len({norm_key(row["question"]) for row in rows}),
    }


def validate_rows(rows, target=TARGET_ROWS):
    if len(rows) != target:
        raise ValueError(f"expected {target} rows, got {len(rows)}")
    seen = set()
    for index, row in enumerate(rows):
        for field in ("question", "answer", "source", "language", "category"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"row {index}: missing {field}")
        text = row["question"] + "\n" + row["answer"]
        if CYRILLIC_RE.search(text):
            raise ValueError(f"row {index}: Cyrillic text found")
        if CHAT_RE.search(text) or URL_RE.search(text) or CTRL_RE.search(text) or "\ufffd" in text:
            raise ValueError(f"row {index}: disallowed content")
        if row["language"] != "sr":
            raise ValueError(f"row {index}: wrong language {row['language']!r}")
        key = norm_key(row["question"])
        if key in seen:
            raise ValueError(f"row {index}: duplicate question {row['question']!r}")
        seen.add(key)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate the curated Serbian SFT corpus")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output JSONL path")
    parser.add_argument("--target", type=int, default=TARGET_ROWS, help="number of rows to generate")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args(argv)

    rows = build_rows(seed=args.seed, target=args.target)
    validate_rows(rows, target=args.target)
    write_corpus(rows, args.out)
    stats = corpus_stats(rows)
    print(f"[serbian_core] wrote {stats['rows']:,} rows -> {args.out}")
    print(f"[serbian_core] avg {stats['avg_question_words']} question words, "
          f"{stats['avg_answer_words']} answer words (median {stats['median_answer_words']})")
    for category, count in stats["categories"].items():
        print(f"  {category:14s} {count:>6,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
