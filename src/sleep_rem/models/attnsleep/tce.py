"""
Voici le TCE (Temporal Context Encoder):
La partie "attention" d'AttnSleep, qui prend la séquence de caractéristiques produite par AFR
et laisse chaque position de la séquence "regarder" les autres positions pour affiner sa représentation
avant la classification finale. (Voir doc/ARCHITECTURE.md section 5)

(Note importante!!):
Les tailles de noyau et dimensions de MRCNN/AFR ont pu être vérifiées précisément
(on les a confirmées empiriquement avec de vrais tenseurs).
Pour le TCE, on saot avec certitude les 2 chiffres documentés par l'équipe,
`num_heads=5` et `d_model=80` (voir configs/model/attnsleep.yaml),
mais PAS le détail exact de l'implémentation interne du papier original
(exemple: les tailles de noyau précises des convolutions causales utilisées pour les projections Q/K/V,
la présence ou non d'un bloc feed-forward classique en plus de l'attention).

Ce fichier est donc notre propre reconstruction raisonnable de l'idée
(avec "attention multi-tête dont les projections Q/K/V passent par des convolutions causales,
pas de simples couches Linear"), et pas un portage ligne-à-ligne vérifié du code original

"Causale" ici ne veut PAS dire que tout le bloc est causal de bout en
bout: Seules les convolutions qui projettent Q/K/V sont causales (la
projection à la position t ne regarde jamais le futur).
L'attention qui suit reste, elle, bidirectionnelle (chaque position peut attendre, "attend", à
n'importe quelle autre position, passée OU future), et c'est voulu:
On encode une époque de 30s en entier d'un coup, ce n'est pas une tâche de génération
séquentielle où il faudrait empêcher de voir le futur
"""

import torch
from torch import nn


class CausalConv1d(nn.Module):
    """Convolution 1D causale:
    La sortie à la position 't' ne dépend QUE des entrées aux positions plus petites ou égales à 't', jamais des positions futures.

    Technique standard (utilisée par exemple dans WaveNet/TCN): On ajoute tout le
    padding nécessaire À GAUCHE seulement (`nn.Conv1d` normal en ajoute des 2
    côtés), ensuite on coupe l'excédent de padding qui se serait retrouvé à droite
    avec un padding symétrique classique
    """

    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        # Padding nécessaire pour qu'une conv de ce kernel_size ne "voie" jamais
        # au-delà de la position courante:
        # kernel_size - 1 positions futures seraient normalement mélangées dans le calcul sans ce décalage.
        self.extra_padding = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=self.extra_padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : (batch, channels, seq_len)
        # nn.Conv1d(padding=k-1) ajoute k-1 positions de padding des 2 côtés,
        # on coupe les k-1 positions EN TROP à la fin (dernier indice de l'axe séquence)
        # pour ne garder que le padding de gauche, ce qui rend la convolution causale
        out = self.conv(x)
        return out[:, :, : -self.extra_padding] if self.extra_padding > 0 else out


class MultiHeadedAttention(nn.Module):
    """Une Multi-Head Attention "classique" (comme dans "Attention
    is all you need"), SAUF que les projections Q/K/V ne sont pas de simples
    couches `Linear`:
    Ce sont des `CausalConv1d`, c'est cette substitution qui donne son nom au "TCE"
    ("convolutions causales" + "attention").
    """

    def __init__(self, num_heads: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) doit être divisible par num_heads ({num_heads})")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads # dimension de chaque "tête" individuelle

        self.query_conv = CausalConv1d(d_model)
        self.key_conv = CausalConv1d(d_model)
        self.value_conv = CausalConv1d(d_model)
        self.output_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_into_heads(self, x: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """(batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k):
        Sépare le vecteur de dimension 'd_model' en `num_heads` morceaux de taille 'd_k',
        pour que chaque tête calcule son propre résultat d'attention en parallèle
        """
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model) -> (batch, seq_len, d_model)"""
        batch_size, seq_len, d_model = x.shape

        # Les CausalConv1d attendent (batch, channels, seq_len), on transpose
        # temporairement, puis on revient à (batch, seq_len, d_model) ensuite
        x_for_conv = x.transpose(1, 2)
        query = self.query_conv(x_for_conv).transpose(1, 2)
        key = self.key_conv(x_for_conv).transpose(1, 2)
        value = self.value_conv(x_for_conv).transpose(1, 2)

        query = self._split_into_heads(query, batch_size, seq_len)
        key = self._split_into_heads(key, batch_size, seq_len)
        value = self._split_into_heads(value, batch_size, seq_len)

        # Attention "produit scalaire mis à l'échelle" standard:
        # À quel point chaque position (query) doit "porter attention" à chaque autre
        # position (key), normalisé par sqrt(d_k) afin de stabiliser les gradients
        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.d_k**0.5)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context = torch.matmul(attn_weights, value)  # (batch, num_heads, seq_len, d_k)

        # On recolle les têtes ensemble:
        # (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.output_proj(context)


class PositionwiseFeedForward(nn.Module):
    """
    Un petit réseau à 2 couches appliqué indépendamment à chaque position de la
    séquence (d'ou "position-wise"), le composant standard d'un bloc
    d'encoder Transformer, en plus de l'attention elle-meme
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Un bloc d'encodeur complet:
    Attention multi-tête (résiduel + LayerNorm) suivie du feed-forward position-wise (résiduel + LayerNorm),
    le TCE empile 2 de ces blocs (voir TCE ci-dessous)
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadedAttention(num_heads, d_model, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Connexion résiduelle "post-norm" (comme dans le 'Transformer' original):
        # On ajoute l'entrée au résultat du sous-bloc AVANT de normaliser,
        # plutôt que de normaliser en premier
        x = self.norm1(x + self.dropout(self.self_attn(x)))
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x


class TCE(nn.Module):
    """Empile 2 EncoderLayer, les hyperparamètres `num_heads=5`/`d_model=80`
    viennent de configs/model/attnsleep.yaml
    (déjà calibrés par nmotre équipe afin de correspondre à la sortie d'AFR).
    """

    def __init__(
        self,
        d_model: int = 80,
        num_heads: int = 5,
        d_ff: int = 160,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (batch, d_model, seq_len),
        la convention "canaux d'abord" utilisée par AFR (et avant lui, MRCNN).
        On la transpose UNE FOIS ici vers la convention standard des blocs d'attention,
        (batch, seq_len, d_model), et on la garde ainsi en sortie
        (prête pour le pooling + la classification finale dans notre model.py)
        """

        # (batch, 80, 80) -> conceptuellement (batch, seq_len, d_model)
        x = x.transpose(1, 2)
        for layer in self.layers:
            x = layer(x)
        return x
