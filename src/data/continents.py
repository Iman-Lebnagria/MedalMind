# src/data/continents.py
"""NOC country code -> continent. NOC codes differ from ISO codes, so we fix the known differences first."""
import pycountry_convert as pc

# NOC (IOC) code -> ISO alpha-3 code, only where they differ. Add more if the build prints unmapped codes.
NOC_TO_ISO3 = {
    "GER": "DEU", "NED": "NLD", "SUI": "CHE", "DEN": "DNK", "GRE": "GRC", "POR": "PRT", "RSA": "ZAF",
    "CRO": "HRV", "BUL": "BGR", "LAT": "LVA", "SLO": "SVN", "UAE": "ARE", "KSA": "SAU", "IRI": "IRN",
    "INA": "IDN", "MAS": "MYS", "PHI": "PHL", "SRI": "LKA", "TPE": "TWN", "CHI": "CHL", "BAH": "BHS",
    "BER": "BMU", "ALG": "DZA", "NIG": "NER", "NGR": "NGA", "CGO": "COG", "MGL": "MNG", "NEP": "NPL",
    "LIB": "LBN", "KUW": "KWT", "OMA": "OMN", "BRU": "BRN", "BRN": "BHR", "VIE": "VNM", "SIN": "SGP",
    "TGA": "TON", "SAM": "WSM", "FIJ": "FJI", "PAR": "PRY", "GUA": "GTM", "HAI": "HTI", "CRC": "CRI",
    "ESA": "SLV", "HON": "HND", "NCA": "NIC", "BAR": "BRB", "ANT": "ATG", "ISV": "VIR", "IVB": "VGB",
    "CAY": "CYM", "ARU": "ABW", "GRN": "GRD", "SKN": "KNA", "VIN": "VCT", "MRI": "MUS", "SEY": "SYC",
    "MAD": "MDG", "MAW": "MWI", "TAN": "TZA", "BOT": "BWA", "ANG": "AGO", "GAM": "GMB", "BUR": "BFA",
    "CHA": "TCD", "GEQ": "GNQ", "MTN": "MRT", "LBA": "LBY", "BAN": "BGD", "BHU": "BTN", "MYA": "MMR",
    "CAM": "KHM", "SOL": "SLB", "VAN": "VUT", "MON": "MCO", "ASA": "ASM", "ZIM": "ZWE", "URU": "URY",
    "SUD": "SDN", "PUR": "PRI",
}
# not countries in the ISO sense, or not in the library: put them by hand
MANUAL = {"AIN": "Other", "EOR": "Other", "KOS": "Europe", "IOA": "Other",
          "BIZ": "North America", "GBS": "Africa", "GUI": "Africa", "LES": "Africa",
          "PLE": "Asia", "TLS": "Asia", "TOG": "Africa", "ZAM": "Africa"}

CONTINENT_NAMES = {"AF": "Africa", "AS": "Asia", "EU": "Europe", "NA": "North America",
                   "SA": "South America", "OC": "Oceania", "AN": "Antarctica"}


def noc_to_continent(noc: str) -> str:
    if noc in MANUAL:
        return MANUAL[noc]
    iso3 = NOC_TO_ISO3.get(noc, noc)
    try:
        iso2 = pc.country_alpha3_to_country_alpha2(iso3)
        return CONTINENT_NAMES[pc.country_alpha2_to_continent_code(iso2)]
    except (KeyError, ValueError):
        return "Other"