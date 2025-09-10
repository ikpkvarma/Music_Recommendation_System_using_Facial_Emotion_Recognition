# create_db.py
import sqlite3

def seed():
    conn = sqlite3.connect('songs.sqlite')
    c = conn.cursor()
    c.execute('''
    CREATE TABLE IF NOT EXISTS songs (
        track_id TEXT PRIMARY KEY,
        track_name TEXT,
        artist_name TEXT,
        genres TEXT,
        popularity INTEGER
    )''')
    # sample cheerful songs
    sample = [
        ('1','Walking On Sunshine','Katrina & The Waves','cheerful',85),
        ('2','Happy','Pharrell Williams','cheerful',90),
        ('3','Good Time','Owl City & Carly Rae Jepsen','cheerful',78),
        # sombre songs
        ('4','Someone Like You','Adele','sombre',92),
        ('5','Fix You','Coldplay','sombre',88),
        ('6','The Night We Met','Lord Huron','sombre',70),
    ]
    c.executemany('INSERT OR REPLACE INTO songs VALUES (?,?,?,?,?)', sample)
    conn.commit()
    conn.close()
    print("DB seeded to songs.sqlite")

if __name__ == '__main__':
    seed()
