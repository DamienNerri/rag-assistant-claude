"""API FastAPI : chaque question est posée en tant que l'utilisateur du jeton JWT."""

import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import AfterValidator, BaseModel, StringConstraints

from app import config
from app.access import UnknownUserError, User, get_user, peut_utiliser
from app.agents import Orchestrator
from app.audit import AuditLog
from app.auth import (
    InvalidTokenError,
    MissingSecretError,
    check_password,
    compte_actif,
    create_token,
    hachage_factice,
    read_token,
    secret,
)
from app.models import get_chat_model
from app.rag import Answer, RagEngine

oauth2 = OAuth2PasswordBearer(tokenUrl="token")


def _lisible(texte: str) -> str:
    """Refuse ce que le journal ou le moteur ne peuvent pas traiter, et les questions vides."""
    if "\x00" in texte or any(0xD800 <= ord(c) <= 0xDFFF for c in texte):
        raise ValueError("caractère interdit")
    if sum(c.isprintable() and not c.isspace() for c in texte) < config.QUESTION_MIN_CHARS:
        raise ValueError("question trop courte")
    return texte


class Question(BaseModel):
    question: Annotated[str, StringConstraints(
        strip_whitespace=True,
        min_length=config.QUESTION_MIN_CHARS,
        max_length=config.QUESTION_MAX_CHARS,
    ), AfterValidator(_lisible)]


class Reponse(BaseModel):
    answer: str
    sources: list[str]


def _non_autorise(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"}
    )


def utilisateur(jeton: Annotated[str, Depends(oauth2)]) -> User:
    """L'utilisateur du jeton ; 401 si le jeton est invalide ou l'utilisateur supprimé."""
    try:
        login = read_token(jeton)
        if not compte_actif(login):
            raise InvalidTokenError("Compte retiré")
        return get_user(login)
    except (InvalidTokenError, UnknownUserError):
        raise _non_autorise("Jeton invalide ou expiré") from None


Utilisateur = Annotated[User, Depends(utilisateur)]


def create_app(engine=None, audit=None, model=None, notion_client=None) -> FastAPI:
    """Crée l'API. Le moteur, le journal et le modèle sont créés au démarrage s'ils manquent."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or RagEngine()
        app.state.audit = audit or AuditLog()
        app.state.model = model or get_chat_model()
        hachage_factice()  # calculé ici : sinon le premier login inconnu répondrait plus lentement
        yield

    app = FastAPI(title="Assistant RAG", lifespan=lifespan)

    @app.exception_handler(MissingSecretError)
    def _sans_secret(request: Request, erreur: MissingSecretError) -> JSONResponse:
        # Le détail (nom du réglage) reste côté serveur.
        return JSONResponse(
            {"detail": "Authentification non configurée"}, status.HTTP_503_SERVICE_UNAVAILABLE
        )

    @app.exception_handler(RequestValidationError)
    def _invalide(request: Request, erreur: RequestValidationError) -> JSONResponse:
        # Sans « input » : ni l'entrée (mot de passe, 5 Mo de texte) ni ses attributs internes.
        erreurs = [{cle: e[cle] for cle in ("loc", "msg", "type")} for e in erreur.errors()]
        return JSONResponse({"detail": erreurs}, status.HTTP_422_UNPROCESSABLE_CONTENT)

    # async : répond même si toutes les files de questions sont occupées.
    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "vector_store": config.VECTOR_STORE}

    @app.post("/token")
    def token(
        formulaire: Annotated[OAuth2PasswordRequestForm, Depends()], response: Response
    ) -> dict[str, str]:
        secret()  # avant le mot de passe : sinon 401 ou 503 dirait s'il est bon
        if not check_password(formulaire.username, formulaire.password):
            raise _non_autorise("Identifiant ou mot de passe incorrect")
        response.headers["Cache-Control"] = "no-store"
        return {"access_token": create_token(formulaire.username), "token_type": "bearer"}

    @app.get("/me")
    def me(user: Utilisateur) -> dict[str, str | list[str]]:
        return {"login": user.login, "role": user.role, "niveaux": list(user.niveaux)}

    @app.post("/ask")
    def ask(demande: Question, user: Utilisateur, request: Request) -> Reponse:
        """Le RAG seul. Journalisé même en cas d'échec."""
        debut = time.perf_counter()
        # Même règle d'agent que /chat.
        agents = ["documents"] if peut_utiliser(user, "documents") else []
        sources = []
        try:
            reponse = Answer(config.NOT_FOUND)
            if agents:
                reponse = request.app.state.engine.ask(demande.question, user)
            sources = reponse.sources
        finally:
            duree_ms = (time.perf_counter() - debut) * 1000
            request.app.state.audit.record(
                user.login, demande.question, agents, sources, duree_ms
            )
        return Reponse(answer=reponse.text, sources=reponse.sources)

    @app.post("/chat")
    def chat(demande: Question, user: Utilisateur, request: Request) -> Reponse:
        """L'orchestrateur, qui journalise lui-même la question."""
        etat = request.app.state
        orchestrateur = Orchestrator(etat.engine, user, etat.audit, etat.model, notion_client)
        reponse = orchestrateur.ask(demande.question)
        return Reponse(answer=reponse.text, sources=reponse.sources)

    return app


app = create_app()
