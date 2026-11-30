-- Base helpdesk fictive de Nordelia (document entièrement fictif, créé pour tester un RAG)
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY,
    demandeur TEXT NOT NULL,          -- donnée personnelle : NE DOIT PAS être indexée
    categorie TEXT NOT NULL,
    probleme TEXT NOT NULL,
    solution TEXT,
    statut TEXT NOT NULL,             -- 'résolu' ou 'en cours'
    date_ouverture TEXT NOT NULL
);

INSERT INTO tickets VALUES
(101, 'Marc Olivier', 'Réseau', 'Le VPN ne se connecte plus depuis le domicile, message « délai dépassé ».', 'Mettre à jour le client VPN en version 5.2, puis redémarrer le poste. Le problème venait de l''ancienne version, incompatible avec la nouvelle passerelle.', 'résolu', '2026-10-02'),
(102, 'Sophie Renard', 'Compte', 'Mot de passe expiré, impossible de se connecter à la messagerie.', 'Changer le mot de passe sur le portail libre-service password.nordelia.example, depuis le réseau de l''entreprise ou le VPN. La nouvelle règle impose 12 caractères minimum.', 'résolu', '2026-10-05'),
(103, 'Claire Dumont', 'Matériel', 'L''imprimante du 2e étage affiche « bourrage papier » en permanence.', 'Ouvrir le capot arrière et retirer le morceau de papier coincé derrière le rouleau. Si le message persiste, éteindre l''imprimante 30 secondes.', 'résolu', '2026-10-08'),
(104, 'Hugo Lambert', 'Logiciel', 'Outlook se ferme tout seul au démarrage.', 'Lancer Outlook en mode sans échec, désactiver le complément « Archivage automatique », puis redémarrer Outlook normalement.', 'résolu', '2026-10-12'),
(105, 'Léa Fontaine', 'Logiciel', 'La caméra ne fonctionne pas dans Teams sur Mac.', 'Ouvrir Réglages Système, puis Confidentialité et sécurité, puis Caméra, et autoriser Microsoft Teams. Redémarrer Teams.', 'résolu', '2026-10-15'),
(106, 'Paul Garnier', 'Compte', 'Accès refusé à l''outil de notes de frais Expensia pour un nouvel arrivant.', 'Le compte Expensia est créé automatiquement 48 heures après l''arrivée. En cas d''urgence, ouvrir un ticket pour une création manuelle.', 'résolu', '2026-10-20'),
(107, 'Inès Morel', 'Matériel', 'Le deuxième écran n''est pas détecté sur un MacBook.', 'Utiliser l''adaptateur USB-C vers HDMI fourni par le service informatique ; les adaptateurs génériques ne sont pas compatibles avec les écrans du bureau.', 'résolu', '2026-10-22'),
(108, 'Julien Masson', 'Réseau', 'Un visiteur n''arrive pas à se connecter au Wi-Fi.', 'Les visiteurs utilisent le réseau « Nordelia-Invités ». Le code du jour est affiché à l''accueil et change chaque matin.', 'résolu', '2026-10-25'),
(109, 'Nadia Perrin', 'Sécurité', 'Perte du téléphone utilisé pour la double authentification (MFA).', 'Appeler le helpdesk au poste 4242 pour réinitialiser la MFA après vérification d''identité, puis enregistrer le nouveau téléphone.', 'résolu', '2026-11-03'),
(110, 'Marc Olivier', 'Logiciel', 'Excel très lent à l''ouverture des gros fichiers.', NULL, 'en cours', '2026-11-20'),
(111, 'Sophie Renard', 'Réseau', 'Coupures de connexion répétées dans la salle de réunion B.', NULL, 'en cours', '2026-11-24');
