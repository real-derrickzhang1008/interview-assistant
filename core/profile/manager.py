"""Personal profile manager with SQLite storage."""

from contextlib import closing
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _get_app_root() -> Path:
    """Get the application root directory.

    Works both in development and when packaged by PyInstaller.
    """
    import sys
    if getattr(sys, "_MEIPASS", None):
        return Path(sys._MEIPASS).parent
    return Path(__file__).parent.parent.parent


DB_DIR = _get_app_root() / "data"
DB_PATH = DB_DIR / "profiles.db"


@dataclass
class Profile:
    """User profile data for interview context."""

    id: Optional[int] = None
    name: str = ""
    desired_position: str = ""
    skills: list[str] = field(default_factory=list)
    work_experience: str = ""
    project_experience: str = ""
    education: str = ""
    job_description: str = ""
    free_text: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_formatted_text(self) -> str:
        """Format profile as a readable text block for LLM prompting."""
        parts = []

        if self.name:
            parts.append(f"姓名: {self.name}")
        if self.desired_position:
            parts.append(f"期望职位: {self.desired_position}")
        if self.skills:
            parts.append(f"技能: {', '.join(self.skills)}")
        if self.work_experience.strip():
            parts.append(f"工作经历:\n{self.work_experience.strip()}")
        if self.project_experience.strip():
            parts.append(f"项目经历:\n{self.project_experience.strip()}")
        if self.education.strip():
            parts.append(f"教育背景:\n{self.education.strip()}")
        if self.free_text.strip():
            parts.append(f"补充信息:\n{self.free_text.strip()}")

        return "\n\n".join(parts)


class ProfileManager:
    """Manages user profiles using SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DB_PATH
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        """Create tables and run lightweight column migrations."""
        with closing(self._get_conn()) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL DEFAULT '',
                    desired_position TEXT NOT NULL DEFAULT '',
                    skills TEXT NOT NULL DEFAULT '[]',
                    work_experience TEXT NOT NULL DEFAULT '',
                    project_experience TEXT NOT NULL DEFAULT '',
                    education TEXT NOT NULL DEFAULT '',
                    job_description TEXT NOT NULL DEFAULT '',
                    free_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
                )
            """)
            # Migrate existing databases created before job_description existed
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(profiles)").fetchall()
            }
            if "job_description" not in cols:
                conn.execute(
                    "ALTER TABLE profiles "
                    "ADD COLUMN job_description TEXT NOT NULL DEFAULT ''"
                )
            conn.commit()

    def save(self, profile: Profile) -> Profile:
        """Insert or update a profile. Returns the saved profile with id."""
        with closing(self._get_conn()) as conn:
            skills_json = json.dumps(profile.skills, ensure_ascii=False)

            if profile.id:
                conn.execute(
                    """
                    UPDATE profiles SET
                        name=?, desired_position=?, skills=?,
                        work_experience=?, project_experience=?,
                        education=?, job_description=?, free_text=?,
                        updated_at=datetime('now', 'localtime')
                    WHERE id=?
                    """,
                    (
                        profile.name,
                        profile.desired_position,
                        skills_json,
                        profile.work_experience,
                        profile.project_experience,
                        profile.education,
                        profile.job_description,
                        profile.free_text,
                        profile.id,
                    ),
                )
            else:
                cursor = conn.execute(
                    """
                    INSERT INTO profiles (
                        name, desired_position, skills,
                        work_experience, project_experience,
                        education, job_description, free_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        profile.name,
                        profile.desired_position,
                        skills_json,
                        profile.work_experience,
                        profile.project_experience,
                        profile.education,
                        profile.job_description,
                        profile.free_text,
                    ),
                )
                profile.id = cursor.lastrowid

            conn.commit()

        # Reload to get timestamps
        return self.get(profile.id) or profile

    def get(self, profile_id: int) -> Optional[Profile]:
        """Get a single profile by ID."""
        with closing(self._get_conn()) as conn:
            row = conn.execute(
                "SELECT * FROM profiles WHERE id=?", (profile_id,)
            ).fetchone()

        if row is None:
            return None
        return self._row_to_profile(row)

    def get_latest(self) -> Optional[Profile]:
        """Get the most recently updated profile."""
        with closing(self._get_conn()) as conn:
            row = conn.execute(
                "SELECT * FROM profiles ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()

        if row is None:
            return None
        return self._row_to_profile(row)

    def list_all(self) -> list[Profile]:
        """List all profiles, newest first."""
        with closing(self._get_conn()) as conn:
            rows = conn.execute(
                "SELECT * FROM profiles ORDER BY updated_at DESC"
            ).fetchall()

        return [self._row_to_profile(r) for r in rows]

    def delete(self, profile_id: int) -> bool:
        """Delete a profile by ID. Returns True if deleted."""
        with closing(self._get_conn()) as conn:
            cursor = conn.execute(
                "DELETE FROM profiles WHERE id=?", (profile_id,)
            )
            conn.commit()
            return cursor.rowcount > 0

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> Profile:
        """Convert a database row to a Profile object."""
        try:
            skills = json.loads(row["skills"])
        except (json.JSONDecodeError, TypeError):
            skills = []

        keys = set(row.keys())
        return Profile(
            id=row["id"],
            name=row["name"] or "",
            desired_position=row["desired_position"] or "",
            skills=skills,
            work_experience=row["work_experience"] or "",
            project_experience=row["project_experience"] or "",
            education=row["education"] or "",
            job_description=(
                row["job_description"] or "" if "job_description" in keys else ""
            ),
            free_text=row["free_text"] or "",
            created_at=row["created_at"] or "",
            updated_at=row["updated_at"] or "",
        )
