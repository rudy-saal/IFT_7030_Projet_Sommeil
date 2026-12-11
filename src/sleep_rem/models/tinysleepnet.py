"""
TinySleepNet (Supratak & Guo, 2020, IEEE EMBC), est notre 4e famille de modèle (optionnelle,
voir doc/ARCHITECTURE.md section 4), une architecture fidèle à l'implémentation
officielle des auteurs (voir github.com/akaraspt/tinysleepnet, TensorFlow 1), portée ici
en PyTorch

Contrairement à CNN1D et AttnSleep (qui classifient chaque époque de 30s de façon
INDÉPENDANTE), TinySleepNet modélise explicitement le CONTEXTE TEMPOREL entre
époques consécutives via un LSTM à mémoire d'état (stateful) sur des séquences de
`SEQ_LENGTH` époques, et c'est tout l'intérêt de ce modèle, pas un détail secondaire.

Ça rend son contrat d'interface **différent** des autres modèles du registre (voir
registry.py pour le contrat uniforme `forward(x) -> logits` des autres familles):
TinySleepNet a besoin de connaître la structure (batch_size, seq_length) de son
entrée ET l'état caché précédent (pour le faire persister À TRAVERS les
mini-batches d'une même nuit).
Entraînement et évaluation passent donc par un script dédié (`scripts/12_train_tinysleepnet.py`), PAS par
`scripts/run_experiment.py::train_or_load_model()` (harnais générique conçu pour
des époques i.i.d., incompatible avec cette architecture).

Composants (fidèles à l'architecture originale, voir model.py/nn.py du dépôt des
auteurs):
  1. CNN (représentation, UNE seule branche contrairement au MRCNN à 2 branches
     d'AttnSleep): conv(128, k=Fs/2, stride=Fs/16) -> maxpool(8) -> dropout ->
     3x conv(128, k=8, stride=1) -> maxpool(4) -> flatten -> dropout.
     Padding "SAME" (convention TensorFlow, voir _same_pad_1d ci-dessous, PyTorch n'a pas
     cette option nativement pour un stride > 1)

  2. LSTM À PORTES D'OEILLETON ("peephole", Gers & Schmidhuber 2000): PyTorch
     `nn.LSTM` ne supporte PAS les connexions d'œilleton nativement, d'où la
     cellule personnalisée `PeepholeLSTMCell` ci-dessous, utilisée dans une boucle
     explicite sur les pas de temps (`PeepholeLSTM`)

  3. Couche de sortie linéaire (2 classes pour notre tâche binaire, 5 dans le
     papier original)

Différences assumées par rapport à l'implémentation originale (documentées, pas
des oublis):
  - Sélection du meilleur modèle: macro-F1 sur validation (notre critère déjà
    établi pour tout le projet, voir doc/decisions/0001-checkpoint-policy.md),
    pas le critère double accuracy+macro-F1 du script original
  - Perte pondérée par classe: poids ∝ inverse fréquence (notre convention déjà
    établie, voir attnsleep/losses.py), pas le poids fixe ad hoc (1.5x pour N1
    seulement) du papier original, qui n'a, de toute façon, pas de sens pour notre
    tâche binaire pour l'instant
  - Budget d'époques réduit (voir configs/model/tinysleepnet.yaml): Le papier
    entraîne jusqu'à 200 époques avec arrêt anticipé après 50 sans amélioration,
    bien au-delà de notre budget de calcul pour ce projet (AttnSleep est déjà le plus
    coûteux du projet jusqu'ici et prend ~40-50 min pour 100 époques)
"""

import torch
from torch import nn

FS_HZ = 100
CNN_FIRST_FILTER_SIZE = FS_HZ // 2 # 50
CNN_FIRST_STRIDE = FS_HZ // 16 # 6
LSTM_HIDDEN_SIZE = 128
SEQ_LENGTH = 20
N_CLASSES = 2


def _same_pad_1d(input_len: int, kernel_size: int, stride: int) -> tuple[int, int]:
    """
    Reproduit le padding "SAME" de TensorFlow (utilisé partout dans
    l'implémentation originale, voir nn.py::conv1d/max_pool1d), que PyTorch ne
    propose pas nativement pour stride > 1.
    Retourne (pad_gauche, pad_droite) à appliquer explicitement via F.pad avant une conv/pool à padding=0

    Formule TF SAME: output_len = ceil(input_len / stride), puis le padding
    total nécessaire pour atteindre cette taille de sortie est réparti avec le
    surplus (si impair) à DROITE, jamais à gauche (convention TensorFlow)
    """
    output_len = -(-input_len // stride)  # ceil division
    pad_total = max((output_len - 1) * stride + kernel_size - input_len, 0)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return pad_left, pad_right


class _SamePaddedConv1d(nn.Module):
    """
    Conv1d + padding "SAME" pré-calculé (longueur d'entrée fixe et connue:
    toujours 3000 points, un epoch de 30s à 100Hz, donc pas besoin de recalculer
    le padding dynamiquement à chaque forward)
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, input_len: int):
        super().__init__()
        self.pad = _same_pad_1d(input_len, kernel_size, stride)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=0)
        self.output_len = -(-input_len // stride)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, self.pad))


class _SamePaddedMaxPool1d(nn.Module):
    def __init__(self, kernel_size: int, stride: int, input_len: int):
        super().__init__()
        self.pad = _same_pad_1d(input_len, kernel_size, stride)
        self.pool = nn.MaxPool1d(kernel_size, stride=stride, padding=0)
        self.output_len = -(-input_len // stride)

    def forward(self, x):
        return self.pool(nn.functional.pad(x, self.pad, value=float("-inf")))


class TinySleepNetCNN(nn.Module):
    """
    Bloc de représentation (une seule branche convolutive), voir docstring du
    module pour la correspondance exacte avec build_cnn()
    dans le dépôt original mis en lien ci-dessus
    """

    def __init__(self, in_channels: int, input_len: int = 3000):
        super().__init__()

        self.conv1 = _SamePaddedConv1d(in_channels, 128, CNN_FIRST_FILTER_SIZE, CNN_FIRST_STRIDE, input_len)
        self.bn1 = nn.BatchNorm1d(128)
        self.pool1 = _SamePaddedMaxPool1d(8, 8, self.conv1.output_len)
        self.drop1 = nn.Dropout(0.5)

        len_after_pool1 = self.pool1.output_len
        self.conv2_1 = _SamePaddedConv1d(128, 128, 8, 1, len_after_pool1)
        self.bn2_1 = nn.BatchNorm1d(128)
        self.conv2_2 = _SamePaddedConv1d(128, 128, 8, 1, self.conv2_1.output_len)
        self.bn2_2 = nn.BatchNorm1d(128)
        self.conv2_3 = _SamePaddedConv1d(128, 128, 8, 1, self.conv2_2.output_len)
        self.bn2_3 = nn.BatchNorm1d(128)
        self.pool2 = _SamePaddedMaxPool1d(4, 4, self.conv2_3.output_len)
        self.drop2 = nn.Dropout(0.5)

        self.output_dim = 128 * self.pool2.output_len

        # Les 4 noyaux de convolution recevant la pénalité L2 dans
        # regularization_loss() (dépôt original), le LSTM et la couche de sortie
        # n'y sont PAS soumis.
        # Exposés ici pour que le script d'entraînement
        # puisse appliquer exactement la même pénalité (voir
        # scripts/12_train_tinysleepnet.py).
        self.l2_penalized_params = [self.conv1.conv.weight, self.conv2_1.conv.weight, self.conv2_2.conv.weight, self.conv2_3.conv.weight]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.drop1(x)

        x = torch.relu(self.bn2_1(self.conv2_1(x)))
        x = torch.relu(self.bn2_2(self.conv2_2(x)))
        x = torch.relu(self.bn2_3(self.conv2_3(x)))
        x = self.pool2(x)

        x = x.flatten(start_dim=1)
        return self.drop2(x)


class PeepholeLSTMCell(nn.Module):
    """
    Cellule LSTM à connexions d'oeilleton (peephole, Gers & Schmidhuber 2000),
    chaque gate (entrée/oubli/sortie) observe directement l'état de la cellule
    `c`, pas seulement l'état caché `h` comme un LSTM standard.
    `torch.nn.LSTM` ne propose PAS cette variante, d'où cette implémentation explicite,
    utilisée pas à pas dans `PeepholeLSTM` ci-dessous (reproduit
    `tf.contrib.rnn.LSTMCell(use_peepholes=True)` du dépôt original).
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        # Une seule couche linéaire combinée pour les 4 portes (entrée, oubli,
        # cellule candidate, sortie), empilées sur la dimension de sortie,
        # convention standard, équivalente à 4 couches séparées mais plus
        # efficace (un seul produit matriciel).
        self.input_to_gates = nn.Linear(input_size, 4 * hidden_size)
        self.hidden_to_gates = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        # Poids d'oeilleton: un vecteur (pas une matrice) par porte, l'état de
        # cellule module chaque unité cachée indépendamment (élément par élément)
        self.peephole_input = nn.Parameter(torch.zeros(hidden_size))
        self.peephole_forget = nn.Parameter(torch.zeros(hidden_size))
        self.peephole_output = nn.Parameter(torch.zeros(hidden_size))
        self.forget_bias = 1.0  # voir forget_bias=1.0 dans le dépôt original

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state
        gates = self.input_to_gates(x) + self.hidden_to_gates(h_prev)
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i + self.peephole_input * c_prev)
        f = torch.sigmoid(f + self.forget_bias + self.peephole_forget * c_prev)
        g = torch.tanh(g)
        c = f * c_prev + i * g
        o = torch.sigmoid(o + self.peephole_output * c)
        h = o * torch.tanh(c)

        return h, c


class PeepholeLSTM(nn.Module):
    """
    Déroule `PeepholeLSTMCell` sur une séquence complète.
    `state` (h, c) est passé explicitement en entrée/sortie
    (plutôt que remis à zéro à chaque appel)
    pour permettre le maintien de l'état À TRAVERS les mini-batches d'une même
    nuit, voir scripts/12_train_tinysleepnet.py pour la logique qui décide quand
    réinitialiser (nouvelle nuit) vs. transmettre (même nuit, chunk suivant)
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = PeepholeLSTMCell(input_size, hidden_size)

    def zero_state(self, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(batch_size, self.hidden_size, device=device)
        return h0, c0

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        `x`: (batch_size, seq_length, input_size). Retourne (sorties
        empilées (batch_size, seq_length, hidden_size), état final (h, c))
        """
        h, c = state
        outputs = []
        for t in range(x.shape[1]):
            h, c = self.cell(x[:, t], (h, c))
            outputs.append(h)
        return torch.stack(outputs, dim=1), (h, c)


class TinySleepNet(nn.Module):
    """
    Assemble CNN + LSTM à oeilletons + couche de sortie.
    Contrat d'appel DÉLIBÉRÉMENT différent des autres modèles du registre
    (voir docstring du module): `forward` prend directement des séquences structurées plutôt
    qu'un batch plat d'époques indépendantes"""

    def __init__(self, in_channels: int):
        super().__init__()
        self.cnn = TinySleepNetCNN(in_channels)
        self.lstm = PeepholeLSTM(self.cnn.output_dim, LSTM_HIDDEN_SIZE)
        self.dropout = nn.Dropout(0.5)
        self.output_layer = nn.Linear(LSTM_HIDDEN_SIZE, N_CLASSES)

    def zero_state(self, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        return self.lstm.zero_state(batch_size, device)

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        `x`: (batch_size, seq_length, in_channels, 3000).
        Retourne (logits (batch_size, seq_length, 2), état final (h, c) à transmettre au chunk
        suivant de la même nuit, ou à remettre à zéro pour une nouvelle nuit)
        """
        batch_size, seq_length = x.shape[0], x.shape[1]
        flat_x = x.reshape(batch_size * seq_length, x.shape[2], x.shape[3])
        features = self.cnn(flat_x)
        features = features.reshape(batch_size, seq_length, -1)

        lstm_out, new_state = self.lstm(features, state)
        lstm_out = self.dropout(lstm_out)

        logits = self.output_layer(lstm_out)
        return logits, new_state


def make_tinysleepnet(in_channels: int) -> TinySleepNet:
    """
    Factory suivant la convention de notre registre (voir registry.py), bien que
    TinySleepNet ne soit PAS entraîné/évalué via le harnais générique
    `train_or_load_model()` (voir docstring du module), exposée ici pour que le
    registre reste la source unique de vérité sur les modèles du projet
    """
    return TinySleepNet(in_channels)
