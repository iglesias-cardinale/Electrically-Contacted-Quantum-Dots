# Electrically-Contacted-Quantum-Dots
Monte Carlo Wave Function Evolution method to simulate simultaneous photon emission from ensemble of electrically contacted quantum dots.

This is the code used to generate the simulation data presented in the manuscript "Probing fluctuations in photon emission statistics of spin injected quantum dots with time dependent electronic excitation" authored by C. Wijesundara, V.P. Iglesias-Cardinale, Y. Lu, H. Fotso, B.Xu, and T.Thomay. The full functionality can be found in ```production.py```, which stochastically produces jump times of single- and multi-photon operators with a given excitation function. 

* Note that the instance of ```qt.mcsolve``` used in ```production.py``` utilizes the ```adams``` integration method.