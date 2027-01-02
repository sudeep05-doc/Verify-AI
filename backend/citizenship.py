"""Citizenship: "Elon Musk is a European citizen" when the record says South Africa, Canada and the United States.

Knowing which countries lie in Europe, and that three other citizenships are a "no", is a matter of a list and not of
reading, so the language models never decide it. This module only reads the claim and compares it with the recorded
citizenships. No model, no network."""
import re
import unicodedata
from collections import namedtuple

# country | names for its people | continent (two for countries on both)
_TABLE = """
Afghanistan|Afghan|Asia
Albania|Albanian|Europe
Algeria|Algerian|Africa
Andorra|Andorran|Europe
Angola|Angolan|Africa
Antigua and Barbuda|Antiguan|North America
Argentina|Argentine,Argentinian|South America
Armenia|Armenian|Asia,Europe
Australia|Australian|Oceania
Austria|Austrian|Europe
Azerbaijan|Azerbaijani|Asia,Europe
Bahamas|Bahamian|North America
Bahrain|Bahraini|Asia
Bangladesh|Bangladeshi|Asia
Barbados|Barbadian|North America
Belarus|Belarusian|Europe
Belgium|Belgian|Europe
Belize|Belizean|North America
Benin|Beninese|Africa
Bhutan|Bhutanese|Asia
Bolivia|Bolivian|South America
Bosnia and Herzegovina|Bosnian|Europe
Botswana|Botswanan|Africa
Brazil|Brazilian|South America
Brunei|Bruneian|Asia
Bulgaria|Bulgarian|Europe
Burkina Faso|Burkinabe|Africa
Burundi|Burundian|Africa
Cambodia|Cambodian|Asia
Cameroon|Cameroonian|Africa
Canada|Canadian|North America
Cape Verde|Cape Verdean|Africa
Central African Republic|Central African|Africa
Chad|Chadian|Africa
Chile|Chilean|South America
China|Chinese|Asia
Colombia|Colombian|South America
Comoros|Comorian|Africa
Republic of the Congo|Congolese|Africa
Democratic Republic of the Congo|Congolese|Africa
Costa Rica|Costa Rican|North America
Croatia|Croatian|Europe
Cuba|Cuban|North America
Cyprus|Cypriot|Europe,Asia
Czech Republic|Czech|Europe
Denmark|Danish|Europe
Djibouti|Djiboutian|Africa
Dominica|Dominican|North America
Dominican Republic|Dominican|North America
Ecuador|Ecuadorian|South America
Egypt|Egyptian|Africa,Asia
El Salvador|Salvadoran|North America
Equatorial Guinea|Equatoguinean|Africa
Eritrea|Eritrean|Africa
Estonia|Estonian|Europe
Eswatini|Swazi|Africa
Ethiopia|Ethiopian|Africa
Fiji|Fijian|Oceania
Finland|Finnish|Europe
France|French|Europe
Gabon|Gabonese|Africa
Gambia|Gambian|Africa
Georgia|Georgian|Asia,Europe
Germany|German|Europe
Ghana|Ghanaian|Africa
Greece|Greek|Europe
Grenada|Grenadian|North America
Guatemala|Guatemalan|North America
Guinea|Guinean|Africa
Guinea-Bissau|Bissau-Guinean|Africa
Guyana|Guyanese|South America
Haiti|Haitian|North America
Honduras|Honduran|North America
Hungary|Hungarian|Europe
Iceland|Icelandic|Europe
India|Indian|Asia
Indonesia|Indonesian|Asia
Iran|Iranian|Asia
Iraq|Iraqi|Asia
Ireland|Irish|Europe
Israel|Israeli|Asia
Italy|Italian|Europe
Ivory Coast|Ivorian|Africa
Jamaica|Jamaican|North America
Japan|Japanese|Asia
Jordan|Jordanian|Asia
Kazakhstan|Kazakh,Kazakhstani|Asia,Europe
Kenya|Kenyan|Africa
Kiribati|I-Kiribati|Oceania
Kosovo|Kosovan,Kosovar|Europe
Kuwait|Kuwaiti|Asia
Kyrgyzstan|Kyrgyz|Asia
Laos|Laotian|Asia
Latvia|Latvian|Europe
Lebanon|Lebanese|Asia
Lesotho|Basotho|Africa
Liberia|Liberian|Africa
Libya|Libyan|Africa
Liechtenstein|Liechtensteiner|Europe
Lithuania|Lithuanian|Europe
Luxembourg|Luxembourgish|Europe
Madagascar|Malagasy|Africa
Malawi|Malawian|Africa
Malaysia|Malaysian|Asia
Maldives|Maldivian|Asia
Mali|Malian|Africa
Malta|Maltese|Europe
Marshall Islands|Marshallese|Oceania
Mauritania|Mauritanian|Africa
Mauritius|Mauritian|Africa
Mexico|Mexican|North America
Micronesia|Micronesian|Oceania
Moldova|Moldovan|Europe
Monaco|Monegasque|Europe
Mongolia|Mongolian|Asia
Montenegro|Montenegrin|Europe
Morocco|Moroccan|Africa
Mozambique|Mozambican|Africa
Myanmar|Burmese|Asia
Namibia|Namibian|Africa
Nauru|Nauruan|Oceania
Nepal|Nepali,Nepalese|Asia
Netherlands|Dutch|Europe
New Zealand|New Zealand,New Zealander|Oceania
Nicaragua|Nicaraguan|North America
Niger|Nigerien|Africa
Nigeria|Nigerian|Africa
North Korea|North Korean,Korean|Asia
North Macedonia|Macedonian|Europe
Norway|Norwegian|Europe
Oman|Omani|Asia
Pakistan|Pakistani|Asia
Palau|Palauan|Oceania
Palestine|Palestinian|Asia
Panama|Panamanian|North America
Papua New Guinea|Papua New Guinean|Oceania
Paraguay|Paraguayan|South America
Peru|Peruvian|South America
Philippines|Filipino,Philippine|Asia
Poland|Polish|Europe
Portugal|Portuguese|Europe
Qatar|Qatari|Asia
Romania|Romanian|Europe
Russia|Russian|Europe,Asia
Rwanda|Rwandan|Africa
Saint Kitts and Nevis|Kittitian|North America
Saint Lucia|Saint Lucian|North America
Saint Vincent and the Grenadines|Vincentian|North America
Samoa|Samoan|Oceania
San Marino|Sammarinese|Europe
Sao Tome and Principe|Sao Tomean|Africa
Saudi Arabia|Saudi,Saudi Arabian|Asia
Senegal|Senegalese|Africa
Serbia|Serbian|Europe
Seychelles|Seychellois|Africa
Sierra Leone|Sierra Leonean|Africa
Singapore|Singaporean|Asia
Slovakia|Slovak|Europe
Slovenia|Slovenian,Slovene|Europe
Solomon Islands|Solomon Islander|Oceania
Somalia|Somali|Africa
South Africa|South African|Africa
South Korea|South Korean,Korean|Asia
South Sudan|South Sudanese|Africa
Spain|Spanish|Europe
Sri Lanka|Sri Lankan|Asia
Sudan|Sudanese|Africa
Suriname|Surinamese|South America
Sweden|Swedish|Europe
Switzerland|Swiss|Europe
Syria|Syrian|Asia
Taiwan|Taiwanese|Asia
Tajikistan|Tajik,Tajikistani|Asia
Tanzania|Tanzanian|Africa
Thailand|Thai|Asia
East Timor|Timorese|Asia
Togo|Togolese|Africa
Tonga|Tongan|Oceania
Trinidad and Tobago|Trinidadian|North America
Tunisia|Tunisian|Africa
Turkey|Turkish|Asia,Europe
Turkmenistan|Turkmen|Asia
Tuvalu|Tuvaluan|Oceania
Uganda|Ugandan|Africa
Ukraine|Ukrainian|Europe
United Arab Emirates|Emirati|Asia
United Kingdom|British|Europe
United States|American|North America
Uruguay|Uruguayan|South America
Uzbekistan|Uzbek,Uzbekistani|Asia
Vanuatu|Ni-Vanuatu|Oceania
Vatican City|Vatican|Europe
Venezuela|Venezuelan|South America
Vietnam|Vietnamese|Asia
Yemen|Yemeni|Asia
Zambia|Zambian|Africa
Zimbabwe|Zimbabwean|Africa
"""
# Other ways to write a country, and earlier states that everyone calls by the country's name today.
_ALIASES = {
    "us": "United States", "u.s": "United States", "u.s.": "United States", "usa": "United States", "united states of america": "United States",
    "uk": "United Kingdom", "u.k": "United Kingdom", "u.k.": "United Kingdom", "britain": "United Kingdom", "great britain": "United Kingdom",
    "united kingdom of great britain and ireland": "United Kingdom",
    "people's republic of china": "China", "republic of ireland": "Ireland", "czechia": "Czech Republic", "turkiye": "Turkey",
    "holland": "Netherlands", "kingdom of the netherlands": "Netherlands", "kingdom of denmark": "Denmark", "burma": "Myanmar",
    "uae": "United Arab Emirates", "timor-leste": "East Timor", "cote d'ivoire": "Ivory Coast", "the gambia": "Gambia", "the bahamas": "Bahamas",
    "state of palestine": "Palestine", "federated states of micronesia": "Micronesia", "swaziland": "Eswatini", "cabo verde": "Cape Verde",
    "british raj": "India", "british india": "India", "dominion of india": "India", "kingdom of italy": "Italy",
    "weimar republic": "Germany", "german reich": "Germany", "german empire": "Germany", "nazi germany": "Germany",
    "west germany": "Germany", "east germany": "Germany", "german democratic republic": "Germany", "russian empire": "Russia",
}
_PEOPLE_OF = {"european": "Europe", "african": "Africa", "asian": "Asia", "north american": "North America", "south american": "South America", "oceanian": "Oceania"}
_EU = {"Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia", "Finland", "France", "Germany", "Greece",
       "Hungary", "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia",
       "Slovenia", "Spain", "Sweden"}
# These do not let their citizens hold another one, so a record listing them beside another country may be out of date.
_ONLY_ONE = {"India", "China", "Japan", "Singapore", "Nepal", "Malaysia", "Indonesia", "Saudi Arabia", "United Arab Emirates", "Kuwait"}


def _plain(text):
    text = unicodedata.normalize("NFKD", text.replace("\u2019", "'"))
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip().casefold()


CONTINENTS, PEOPLE, _PLACES = {}, {}, {}
for _line in _TABLE.strip().splitlines():
    _name, _people, _where = _line.split("|")
    CONTINENTS[_name], PEOPLE[_name] = set(_where.split(",")), _people.split(",")
    for _word in [_name, *PEOPLE[_name]]:
        _PLACES.setdefault(_plain(_word), set()).add(_name)
for _word, _name in _ALIASES.items():
    _PLACES.setdefault(_word, set()).add(_name)
_NAMES = {_plain(name): name for name in CONTINENTS} | _ALIASES

_PEOPLES = {_plain(word) for people in PEOPLE.values() for word in people} - set(_NAMES)


def only_a_people(name):
    """"American", "An Indian": a word that describes, not somebody's name."""
    return re.sub(r"^(?:an?|the)\s+", "", _plain(name)) in _PEOPLES


# places: the countries that would make the claim true; region: "Europe" when it names no single country
Claim = namedtuple("Claim", "subject places region denied plain past")
Answer = namedtuple("Answer", "holds because")

_WHO = r"(?P<who>[^\W\d_][^,;:]*?)"
_KIND = r"(?:naturali[sz]ed\s+|legal\s+|current\s+)?"
_PLACE = r"(?P<place>[^\W\d_][\w.' -]*?)"
_CLAIMS = [re.compile(pattern, re.I) for pattern in (
    rf"^{_WHO}\s+(?:is|was|became)\s+(?P<neg>not\s+|never\s+)?(?:an?\s+)?{_KIND}{_PLACE}\s+(?:citizen|national)$",
    rf"^{_WHO}\s+(?:is|was|became)\s+(?P<neg>not\s+|never\s+)?an?\s+{_KIND}(?:citizen|national)\s+of\s+{_PLACE}$",
    rf"^{_WHO}\s+(?:has|had|holds?|held)\s+(?P<neg>no\s+)?{_PLACE}\s+(?:citizenship|nationality)$",
    rf"^{_WHO}(?:'s?)\s+(?:citizenship|nationality)\s+(?:is|was)\s+(?P<neg>not\s+)?{_PLACE}$",
    rf"^The\s+(?:citizenship|nationality)\s+of\s+{_WHO}\s+(?:is|was)\s+(?P<neg>not\s+)?{_PLACE}$",
)]
_NOBODY = re.compile(r"^(?:he|she|it|they|we|you|i|this|that|there|who|everyone|every|all|no|most|many|some|an?|the)\b", re.I)
_PLAIN_CLAIM = re.compile(rf"^{_WHO}\s+(?:is|was)\s+(?P<neg>not\s+)?(?:an?\s+)?(?P<place>[A-Z][\w.' -]*?)$")


def _region(place):
    """(countries, "Europe" or "") for "European", "Indian", "the United States" or "a European country"."""
    place = re.sub(r"^(?:the|an?|any)\s+", "", _plain(place).rstrip("."))
    place = re.sub(r"\s+(?:country|nation|state)$", "", place)
    if place in ("eu", "european union"):
        return _EU, "the European Union"
    continent = _PEOPLE_OF.get(place) or next((name for name in _PEOPLE_OF.values() if name.casefold() == place), "")
    if continent:
        return {name for name, where in CONTINENTS.items() if continent in where}, continent
    return _PLACES.get(place) or _PLACES.get(place + ".") or set(), ""


def claimed(claim):
    """The citizenship a claim gives someone, or None. `plain` marks "X is European", which says less than "citizen"."""
    text = re.sub(r"\s+", " ", claim.replace("\u2019", "'")).strip().rstrip(".!")
    for pattern in [*_CLAIMS, _PLAIN_CLAIM]:
        if match := pattern.match(text):
            places, region = _region(match["place"])
            if places and not re.search(r"\b(?:and|or|who|which|that)\b", match["who"]) and (
                    _plain(match["who"]) not in _PLACES and not _NOBODY.match(match["who"])):
                if pattern is _PLAIN_CLAIM and _plain(match["place"]) in _NAMES:
                    return None         # "X is France"
                return Claim(match["who"], places, region, bool(match["neg"]), pattern is _PLAIN_CLAIM,
                             bool(re.match(r"\s+(?:was|became|had|held)\b", text[match.end("who"):])))
    return None


def same_person(name, label):
    """Is the record's name the claim's? "Musk" alone is not enough to pick a person."""
    ours, theirs = (re.findall(r"[^\W_]+", _plain(text)) for text in (name, label))
    return ours == theirs or (len(ours) >= 2 and set(ours) <= set(theirs))


def _listed(names):
    names = [f"the {name}" if re.match(r"United |Netherlands|Philippines|Maldives|Bahamas|Czech|Dominican Rep", name) else name for name in names]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def judge(asked, held):
    """Answer for the recorded citizenships [(country, ended?)], or None when the record does not settle it."""
    known = [(_NAMES.get(_plain(country)), ended) for country, ended in held]
    if not known or not any(name for name, _ in known):
        return None
    current = list(dict.fromkeys(name for name, ended in known if name and not ended))
    # "Einstein was a German citizen" is about any time, "is" about today.
    matching = [name for name in (dict.fromkeys(name for name, _ in known if name) if asked.past else current) if name in asked.places]
    if matching:
        if set(matching) <= _ONLY_ONE and len(current) > 1 and not asked.past:
            return None
        if asked.region == "Europe" and not set(matching) & _EU:
            return None                 # a British "European citizen": of the continent yes, of the Union no
        because = f"{'is' if set(matching) <= set(current) else 'was'} a citizen of {_listed(matching)}" + (
            f", which is in {asked.region}" if asked.region and len(matching) == 1 else "")
        return Answer(not asked.denied, because)
    # A "no" needs a record without gaps: no earlier citizenship that fits, and no state we cannot place.
    if any(name is None or name in asked.places for name, _ in known) or not current:
        return None
    where = {1: "which is not", 2: "neither of which is"}.get(len(current), "none of which is")
    outside = f", {where} in {asked.region}" if asked.region else ""
    return Answer(asked.denied, f"is a citizen of {_listed(current)}{outside}")


def words_for(asked):
    """A pattern for the claimed region and its countries and peoples, to look for in the person's own article."""
    words = {word for name in asked.places for word in [name, *PEOPLE[name]]}
    words |= {people for people, continent in (("European", "Europe"), ("African", "Africa"), ("Asian", "Asia")) if asked.region == continent}
    if "United States" in asked.places:
        words |= {"U.S.", "US"}
    if "United Kingdom" in asked.places:
        words |= {"UK", "English", "Scottish", "Welsh"}
    return re.compile(rf"(?<!\w)(?:{'|'.join(re.escape(word) for word in sorted(words, key=len, reverse=True))})(?!\w)")


_ABOUT_CITIZENSHIP = re.compile(r"\b(?:citizens?|citizenship|naturali[sz]\w*|nationality|nationals?|passports?)\b", re.I)
_ORIGIN = re.compile(r"\b(?:born|descent|ancestry|ancestors?|origins?|heritage|parents?|father|mother|grandparents?|grandfather|grandmother|emigrated|immigrated)\b", re.I)
_BORN = re.compile(r"\b(?:born|birth)\b", re.I)


def doubt(asked, sentences):
    """A sentence of the person's own article that could make the claim true after all, or "". """
    named = words_for(asked)
    for place, sentence in enumerate(sentences):
        if not named.search(sentence):
            continue
        if _ABOUT_CITIZENSHIP.search(sentence):
            return sentence
        # "X is Indian" can also mean where someone is from.
        if asked.plain and (place < 2 or (place < 60 and (_BORN if asked.region else _ORIGIN).search(sentence))):
            return sentence
    return ""
