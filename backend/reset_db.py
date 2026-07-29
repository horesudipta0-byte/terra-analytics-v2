import asyncio
import os
import shutil
from pathlib import Path
from backend.core.database import engine, Base
from backend.core.config import settings

async def reset_db():
    print("Dropping all tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    print("Database tables recreated.")

def clear_storage():
    for directory in (settings.STORAGE_RAW_DIR, settings.STORAGE_PROCESSED_DIR, settings.STORAGE_DELIVERABLES_DIR):
        print(f"Clearing directory: {directory}")
        if directory.exists():
            for item in directory.iterdir():
                try:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
                except Exception as e:
                    print(f"Error removing {item}: {e}")

if __name__ == "__main__":
    asyncio.run(reset_db())
    clear_storage()
    print("Reset complete.")
