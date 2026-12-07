
from app.config import settings
from app.db import SessionLocal, User
from app.auth import hash_password

with SessionLocal() as db:
    user = db.query(User).filter_by(
        username=settings.admin_user
    ).first()

    if user:
        user.password_hash = hash_password(settings.admin_password)
        user.role = "admin"
        db.commit()
        print("Admin password updated successfully!")
    else:
        user = User(
            username=settings.admin_user,
            password_hash=hash_password(settings.admin_password),
            role="admin"
        )
        db.add(user)
        db.commit()
        print("Admin account created successfully!")
