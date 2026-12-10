"""Oyun motoruna özel istisna sınıfları."""


class GameEngineError(Exception):
    """Temel oyun motoru istisnası."""


class InvalidColumnError(GameEngineError, ValueError):
    """Geçersiz veya aralık dışı sütun hatası."""


class ColumnFullError(GameEngineError, ValueError):
    """Dolu sütuna hamle hatası."""


class InvalidCoordinateError(GameEngineError, ValueError):
    """Geçersiz tahta koordinatı hatası."""


class GameOverError(GameEngineError, RuntimeError):
    """Bitmiş oyunda hamle hatası."""


class EmptyHistoryError(GameEngineError, RuntimeError):
    """Boş hamle geçmişinde geri alma hatası."""
