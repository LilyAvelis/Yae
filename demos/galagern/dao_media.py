"""Human-facing media catalog. Results identify objects only by Deva and DAO."""

import os
from pathlib import PureWindowsPath
import shlex
import unicodedata

from dao_deva import MEDIA, decode_deva80

AUDIO = frozenset(".aac .aif .aiff .alac .amr .ape .flac .m4a .mid .midi .mp3 .ogg .opus .wav .wma".split())
VIDEO = frozenset(".3gp .avi .flv .m2ts .m4v .mkv .mov .mp4 .mpeg .mpg .mts .ogv .vob .webm .wmv".split())

SCHEMA = """
create table if not exists media (
    id blob primary key references address(id),
    format text not null,
    kind text not null check(kind in ('image','audio','video'))
) without rowid;
create index if not exists media_format on media(kind,format);
create table if not exists media_alias (
    alias_id integer primary key,
    id blob not null references media(id),
    name text not null,
    normalized text not null,
    is_primary integer not null check(is_primary in (0,1)),
    unique(id,normalized)
);
create unique index if not exists media_primary on media_alias(id) where is_primary=1;
create index if not exists media_alias_exact on media_alias(normalized);
create virtual table if not exists media_search using fts5(
    normalized, content='media_alias', content_rowid='alias_id', tokenize='trigram case_sensitive 1'
);
create trigger if not exists media_alias_insert after insert on media_alias begin
    insert into media_search(rowid,normalized) values (new.alias_id,new.normalized);
end;
create trigger if not exists media_alias_delete after delete on media_alias begin
    insert into media_search(media_search,rowid,normalized) values ('delete',old.alias_id,old.normalized);
end;
create trigger if not exists media_alias_update after update of normalized on media_alias begin
    insert into media_search(media_search,rowid,normalized) values ('delete',old.alias_id,old.normalized);
    insert into media_search(rowid,normalized) values (new.alias_id,new.normalized);
end;
"""


def normalize(text):
    return unicodedata.normalize("NFC", text.casefold())


def media_format(name):
    extension = PureWindowsPath(name).suffix.lower()
    if extension not in MEDIA:
        raise ValueError("Unexpected format in Deva snapshot")
    kind = "audio" if extension in AUDIO else "video" if extension in VIDEO else "image"
    return extension[1:], kind


def seed(db):
    db.executescript(SCHEMA)
    rows = db.execute("""
        select id,path from address
        where not exists (select 1 from media where media.id=address.id)
    """)
    added = 0
    with db:
        for key, encoded_source in rows:
            name = PureWindowsPath(os.fsdecode(encoded_source)).name
            # SQLite FTS uses Unicode scalar values. The DAO slot still identifies
            # entries with unpaired UTF-16 code units in their original names.
            name = name.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
            kind_format, kind = media_format(name)
            db.execute("insert into media values (?,?,?)", (key, kind_format, kind))
            db.execute("insert into media_alias(id,name,normalized,is_primary) values (?,?,?,1)",
                       (key, name, normalize(name)))
            added += 1
    return {"added": added, "total": db.execute("select count(*) from media").fetchone()[0]}


def title(db, text, name, primary):
    key = decode_deva80(text)
    if not name.strip() or "\0" in name:
        raise ValueError("Alias must be non-empty and contain no NUL")
    normalized = normalize(name)
    if db.execute("select 1 from media where id=?", (key,)).fetchone() is None:
        raise ValueError("No media entry for this Deva")
    with db:
        if primary:
            db.execute("delete from media_alias where id=? and normalized=? and is_primary=0",
                       (key, normalized))
            db.execute("update media_alias set name=?,normalized=? where id=? and is_primary=1",
                       (name, normalized, key))
        else:
            db.execute("""insert into media_alias(id,name,normalized,is_primary) values (?,?,?,0)
                          on conflict(id,normalized) do nothing""", (key, name, normalized))
    return {"deva": text, "alias": name}


def search(db, query, kind=None, extension=None, limit=25):
    query = normalize(query.strip())
    if not query or "\0" in query:
        raise ValueError("Enter a non-empty alias query")
    if kind not in (None, "image", "audio", "video"):
        raise ValueError("Media kind must be image, audio or video")
    if not 1 <= limit <= 1000:
        raise ValueError("Limit must be between 1 and 1000")
    if extension is not None:
        extension = extension.lower().lstrip(".")
    if len(query) >= 3:
        source = "media_search join media_alias f on f.alias_id=media_search.rowid"
        condition = "media_search match ?"
        needle = '"' + query.replace('"', '""') + '"'
    else:
        source, condition, needle = "media_alias f", "instr(f.normalized,?)>0", query
    rows = db.execute(f"""
        with matches as (
            select f.id,min(case when f.normalized=? then 0 else 1 end) as rank
            from {source} join media m on m.id=f.id
            where {condition} and (? is null or m.kind=?) and (? is null or m.format=?)
            group by f.id
        )
        select a.deva,a.directory,a.slot,a.sign,p.name,m.kind,m.format
        from matches join address a using(id) join media m using(id)
        join media_alias p on p.id=a.id and p.is_primary=1
        order by matches.rank,p.normalized,a.directory,a.slot limit ?
    """, (query, needle, kind, kind, extension, extension, limit))
    return [{"deva": deva, "dao": {"directory": directory, "slot": slot, "sign": chr(sign)},
             "title": name, "kind": category, "format": fmt}
            for deva, directory, slot, sign, name, category, fmt in rows]


def stats(db):
    return [{"kind": kind, "format": fmt, "count": count} for kind, fmt, count in db.execute(
        "select kind,format,count(*) from media group by kind,format order by kind,count(*) desc,format"
    )]


def execute_dao(db, command, gpu=None, resident=False):
    tokens = shlex.split(command)
    if not tokens or len(tokens[0]) != 3 or tokens[0][0] != "媒":
        raise ValueError("Expected a three-glyph command in the 媒 branch")
    _, branch, action = tokens[0]
    args = tokens[1:]
    if resident and (gpu is None or (branch, action) not in (("名","查"),("式","汇"))):
        raise ValueError("Resident mode requires a CUDA media search or format summary")
    if branch == "名":
        if action == "查" and 1 <= len(args) <= 3:
            query = args[0]
            kind = None
            if len(args) >= 2 and args[1] != "*":
                kind = {"图": "image", "音": "audio", "影": "video"}.get(args[1])
                if kind is None:
                    raise ValueError("Media classes: 图 (image), 音 (audio), 影 (video), * (any)")
            extension = args[2] if len(args) == 3 else None
            return gpu.search(query, kind, extension, resident) if gpu else search(db, query, kind, extension)
        if action in ("改", "添") and len(args) == 2:
            result = title(db, args[0], args[1], action == "改")
            if gpu:
                gpu.version = None
            return result
    if branch == "式" and action == "汇" and not args:
        return gpu.stats(resident) if gpu else stats(db)
    if branch == "库" and action == "建" and not args:
        result = seed(db)
        if gpu and result["added"]:
            gpu.version = None
        return result
    raise ValueError("Invalid media command or argument count")
