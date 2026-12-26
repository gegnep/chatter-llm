"""Curated multi-tier English Twitch channel roster for JustLog ETL."""

JUSTLOG_HOSTS = [
    "logs.zonian.dev",
    "logxx.dev",
]

# User seed channels (mix of big active/offline chats and smaller conversational streams)
SEED_CHANNELS = [
    "ludwig",
    "atrioc",
    "supertf",
    "northernlion",
    "elis",
    "squeex",
    "slimeirl",
    "pge4",
    "pengeg",
    "cloud3744",
]

# Additional diverse English channels (conversational variety, active offline chats, emote culture)
EXTRA_CHANNELS = [
    "moonmoon",
    "jerma985",
    "dougdoug",
    "stanz",
    "pointcrow",
    "smallant",
    "connoreatspants",
    "cohhcarnage",
    "vinesauce",
    "vargskelethor",
    "limmy",
    "qtcinderella",
    "maya",
    "extraemily",
    "simpleflips",
    "rtgame",
    "clintstevens",
    "barbarousking",
    "dansgaming",
    "lirik",
    "valkyrae",
    "caseoh_",
    "michaelreeves",
    "willneff",
    "fuslie",
    "lilaggy",
    "robcdee",
    "mang0",
]

ALL_CHANNELS = SEED_CHANNELS + [c for c in EXTRA_CHANNELS if c not in SEED_CHANNELS]

KNOWN_BOTS = {
    "nightbot",
    "streamelements",
    "fossabot",
    "moobot",
    "streamlabs",
    "sery_bot",
    "soundalerts",
    "wizebot",
    "supibot",
    "pajbot",
    "kattah",
    "botrixoficial",
    "streamstickers",
    "pokemoncommunitygame",
    "pretzelrocks",
    "own3d",
    "tangiabot",
    "commanderroot",
    "creatisbot",
    "buttsbot",
    "kofistreambot",
    "drapsnatt",
    "stay_hydrated_bot",
    "gegnep",
    "penisegg",
    "xalenor826",
}
