"""Apprentissage par renforcement (RL) pour drAIver.

RL de vitesse, le volant reste à model.pth (actuel : train_rl_vitesse.py, play_rl_vitesse.py) :
    speed_env, speed_game, speed_policy, speed_trainer, speed_sim, speed_dashboard

Communs aux deux :
    ppo (l'algorithme), config, calibration, vision (la route), windows_io (manette, clavier),
    trainer (pause, reprise, déblocage), env (erreur de respawn), dashboard (style de la fenêtre de suivi)

Premier RL, direction et frein (archivé : archives/premier_rl/, échec de l'étape 18) :
    policy, reward, sim, et la plus grande partie de env et trainer
"""
