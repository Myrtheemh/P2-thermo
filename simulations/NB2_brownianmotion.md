# NB 2: Brownian motion

```python
import numpy as np
import matplotlib.pyplot as plt
```

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```


## Recap en uitbreiding

Je hebt al gezien hoe je een botsend deeltjesmodel maakt. Je startte toen met 1 of 2 deeltjes en kan dit uitbreiden naar ~100 deeltjes. Daarbij is het logisch om gebruik te maken van classes.

Voor het maken van een simulatie van gasmoleculen in een gesloten volume zal je logischerwijs de volgende stappen doorlopen:
1. bepalen van initiële condities
2. definiëren van de deeltjes
3. definiëren van volume met randvoorwaarden
4. simulaties bestaande uit:
    - bepaling van positie van deeltjes
    - controleren op onderlinge botsingen 
    - controleren op botsingen met wanden
    - aanpassen van eigenschappen zoals totaal volume of temperatuur
    - opslaan van gegevens
    
```{note}
Alhoewel het interessant is om steeds een animatie te maken van de beweging van de deeltjes, vraagt dit veel rekentijd. Je kan ook regelmatig een plot maken om te controleren of het programma werkt zoals je verwacht.
```


### De initiële condities

In onze simulatie gaan we uit van een aantal aannames. Bij deze aannames wil je dat de simulatie een voorspellende waarde heeft voor een reëel systeem, maar ook dat de benodigde rekenkracht voor het uitvoeren van de simulatie op te brengen is. We kiezen daarom voor de volgende condities:

- Onze model heeft een beperkt en constant aantal deeltjes.
- We maken gebruik van een 2D simulatie.
- De deeltjes voelen geen onderlinge kracht en ondergaan alleen elastische botsingen.
- (tijdens simuleren) De tijdstap is voldoende klein. (d.w.z. de afgelegde weg $v_0*dt$ is klein in vergelijking met de diameter van de deeltjes, zodat we geen botsingen missen)

Hieronder geven we een aantal constanten voor onze code. Om de simulatie straks te kunnen interpreteren, vergelijken we deze eerst met een realistische situatie:

```{exercise} Lucht in een fietsband
:label: ex-recap-1

Als model gaan we uit van een deel van het volume van een fietsband die onder een druk van 10 bar staat. Laat zien dat het gemiddelde volume $V_{molecuul}$ ongeveer overeenkomt met een kubus met ribben van $1.6 \; \mathrm{nm}$ is. Het antwoord gebruik je zo direct in de code hieronder. 
```

```{solution} ex-recap-1
Zie de eerstvolgende code cel met de aanduiding exercise 1.

```

De simulatie die we gaan maken bevat maar twee dimensies. We kunnen het oppervlak per deeltje in deze simulatie daarom kiezen als het zojuist berekende $V_\text{molecuul}^{2/3}$.

Voor de gemiddelde snelheid, $v$, van een molecuul geldt dat

$$
    \frac{1}{2}m\left< v^2\right> = \frac{f}{2} k_B T.
$$

Hierbij is $m$ de massa van het deeltje, $f$ het aantal dimensies, $k_B$ de constante van Boltzmann en $T$ de temperatuur.

```{exercise} Snelheid van een gasmolecuul
:label: ex-recap-2
Laat zien dat de snelheid van een gasmolecuul bij kamertemperatuur in twee dimensies ongeveer $4\cdot 10^2 \, \mathrm{m/s}$ is.
Ook deze heb je hierna nodig.
```

```{solution} ex-recap-2
Zie de codecel met aanduiding exercise 2.
```

```{exercise} Radius
:label: ex-recap-3
In de python cell hieronder staan enkele waarden gegeven. Het aantal deeltjes $N=40$ is beperkt, dit om de rekentijd van het model te beperken. 
```

```{solution} ex-recap-3
Zie de codecel met aanduiding exercise 2.
```

```{exercise} DT
:label: ex-recap-4
Bekijk de waarde van `DT`. Hoe zorgt deze waaarde ervoor dat het onwaarschijnlijk is dat een botsing gemist wordt? Zet in het groene commentaar bij elke constante in welk eenheid deze wordt weergegeven.
```

Onze simulatie modelleert dus een klein systeem zonder rekening te houden met de kracht tussen de luchtmoleculen. Je zult zien dat we toch al behoorlijk wat van de processor vragen om deze berekeningen te doen. Om een meer realistische modelsimulatie te maken is daarom een serieuze uitdaging, die veel wiskunde en programmeerervaring vraagt. Op dit ogenblik wordt dit bijvoorbeeld gevraagd bij een van de eerste opdrachten van het vak 'Computational Physics' van de master Applied Physics. 

```python
#Exercise 1:

# Constanten en gegevens
k_B = 1.380649e-23    # Boltzmannconstante [J/K]
T   = 293             # temperatuur [K] (kamertemperatuur)
p   = 10e5            # druk: 10 bar = 10 * 10^5 Pa

# Ideale gaswet voor molecuul: p * V = N * k_B * T -> per molecuul: p * V = k_B * T ->  V = k_B * T / p
V_molecuul = k_B * T / p          # [m^3]

# Ribbe van een kubus met dit volume
ribbe = V_molecuul**(1/3)         # [m]

print(f"V_molecuul = {V_molecuul:.2e} m^3")
print(f"ribbe      = {ribbe:.2e} m = {ribbe*1e9:.2f} nm")
```

```python
#Exercise 2:
# Constanten en gegevens
k_B = 1.380649e-23        # Boltzmannconstante [J/K]
T   = 293                 # kamertemperatuur [K]
u   = 1.66054e-27         # atomaire massa-eenheid [kg]
m   = 28 * u              # massa N2-molecuul [kg]
f   = 2                   # aantal dimensies in de simulatie

# 1/2 * m * <v^2> = f/2 * k_B * T  ->  v = sqrt(f * k_B * T / m)
v = np.sqrt(f * k_B * T / m)

print(f"m = {m:.2e} kg")
print(f"v = {v:.0f} m/s")
```

```python tags=["NB2_init"] editable=true slideshow={"slide_type": ""}
#Exercise 3 en 4:
#Als je 1 lengte-eenheid = 1 nm kiest, kloppen de waarden met de fietsband. 
#Want: De doos is 10 × 10 = 100 eenheden^2 groot, met 40 deeltjes. 
#Per deeltje is dat A_sim = 100 / 40 = 2,5 eenheden^2.

BOX_SIZE_0 = 10                # Hoogte en lengte startvolume, dus de doos is 10 nm × 10 nm
N = 40                         # Aantal deeltjes (in simulatie-eenheden)
V_0 = 1                        # Startsnelheid van deeltjes
RADIUS = 0.3                   # Straal van moleculen (0.3 eenheden, dus 0.3 nm)
DT = 0.1 * RADIUS / V_0        # Tijdstap om geen botsing te missen. 
                               # Per stap legt een deeltje afstand V_0·DT = 0,1·RADIUS af,
                               # dus maar 10% van zijn straal. Zo kunnen deeltjes nooit door elkaar heen springen zonder dat de botsing gezien wordt.

L_eenheid = 1e-9 # 1 lengte-eenheid in de simulatie is 1 nm = 10^-9 m.
v_eenheid = 417 # 1 snelheidseenheid is 417 m/s, de snelheid uit oefening 2. 
t_eenheid = L_eenheid / v_eenheid # Tijd = afstand / snelheid. Eén tijdseenheid is de tijd die een deeltje nodig heeft om 1 nm af te leggen met 417 m/s.
A_deeltje = BOX_SIZE_0**2 / N # Totale oppervlakte van de doos per molecuul.
ribbe = np.sqrt(A_deeltje)

print(f"Oppervlak per deeltje: {A_deeltje:.2f} nm^2 -> ribbe {ribbe:.2f} nm")
print(f"Straal molecuul: {RADIUS * L_eenheid:.1e} m")
print(f"Tijdstap: {DT * t_eenheid:.1e} s")
```

### Particle class
Ons `ParticleClass` definieert van een deeltje de massa $m$, snelheid $v$, positie $r$, en straal $R$. De positie moet per tijdstap bepaald worden. 

Nieuw aan `ParticleClass` zijn twee properties, nl. `momentum` en `kin_energy`. Een property is eigenlijk een variabele die samenhangt met de waarde van andere variabelen binnen de klasse. Om de interne consistentie te bewaren moet je de juiste waarde van deze variabele dus telkens afleiden en dat doe je met een functie. Zo geeft `kin_energy` de kinetische energie terug van het deeltje door die af te leiden van de variabelen `m` en `v`.

Buiten `ParticleClass` voegen we twee functies toe, die je ook al hebt gezien. De eerste heet `collide_detection` en detecteert of twee deeltjes onderling overlappen en dus botsen. De tweede heet `particle_collision` en berekent de nieuwe snelheden van de twee deeltjes ten gevolge van hun botsing.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
# Maken van de class
class ParticleClass:
    def __init__(self, m, v, r, R):
        """ maakt een deeltje (constructor) """
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R

    def update_position(self):
        """ verandert positie voor één tijdstap """
        self.r += self.v * DT 
            
    @property #Met @property schrijf je deeltje.momentum, alsof het een gewone variabele is. En zonder @property schrijf je deeltje.momentum(), met haakjes, want dan is het een functie.
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
    #Momentum en kinetische energie horen bij één deeltje, dus staan binnen de 'class'.
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    dx = p1.r[0]-p2.r[0]
    dy = p1.r[1]-p2.r[1]
    rr = p1.R + p2.R
    return  dx**2+dy**2 < rr**2 
    #Note: np.linalg.norm(p1.r - p2.r) < (p1.R + p2.R) had ook gekund, maar is veel langzamer. Controleer zelf!

def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)

    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
#collide_detection en particle_collision staan buiten de class, omdat ze over twee deeltjes tegelijk gaan.
    
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r
```

### Volume en randvoorwaarden

Voor het volume maken we gebruik van het oppervlak van een `pyplot`, net zoals we dat in de vorige werkbladen gedaan hebben. Daar is op dit ogenblik niets anders voor nodig dan een functie die de deeltjes laat botsen met de wanden.

Je hebt hiervoor al een voorbeeld van gezien, maar hieronder gebruiken we een andere vorm. Als je code ontwikkelt is het zaak om regelmatig en structureel te controleren of je code klopt. Het maakt daarbij niet uit of de code door jezelf is gemaakt, door een ander (zoals de docent) is aangeboden of van een generatieve AI komt. Hoe langer je code toevoegt zonder een controle uit te voeren hoe groter de kans is dat je fout op fout stapelt en niet meer kan traceren wat er precies mis is. 

We maken gebruik van een truc die in veel simulaties wordt gebruikt: we maken gebruik van periodieke randvoorwaarden. In dit geval wil dit zeggen dat een deeltje dat botst met de wand aan de ene kant van het volume, aan de andere kant verschijnt met exact dezelfde snelheid. Op deze manier verandert de snelheid van een deeltje niet bij het botsen met de wand en blijven alle behoudswetten gelden. Die behoudswetten kunnen we straks goed controleren.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def box_collision(particle: ParticleClass):
    ''' botsing met wanden geeft periodieke randvoorwaarden '''
    for i in range(2):
        if particle.r[i] > BOX_SIZE_0 / 2:
            particle.r[i] -= BOX_SIZE_0 
        elif particle.r[i] < -BOX_SIZE_0 / 2:
            particle.r[i] += BOX_SIZE_0
```

### Maken van de simulatie

Nu dat we alle benodigde functies hebben, kunnen we ze in de juiste structuur zetten om de simulatie uit te voeren.


#### Bepaling positie deeltjes

Eerst moeten we alle deeltjes aanmaken en de startwaardes van hun variabelen invoeren:


```{exercise}
:label: ex-recap-5
Leg uit dat d.m.v. onderstaande code de deeltjes allemaal dezelfde snelheid hebben en uniform verdeeld zijn over de box.
```

```{solution} ex-recap-5
Zelfde snelheid: vx wordt willekeurig gekozen tussen −V_0 en V_0. Daarna wordt vy zo berekend dat (vx)^2 + (vy)^2 = (V_0)^2. De grootte van de snelheid is daardoor np.sqrt(vx² + vy²) = V_0, voor elk deeltje hetzelfde. Alleen de richting verschilt.
Uniform verdeeld: de x- en y-positie worden allebei met np.random.uniform gekozen. Elke plek in de box heeft dus evenveel kans. De grenzen liggen RADIUS van de wand af, zodat geen deeltje half buiten de box begint.
```

```python tags=["NB2_init"] editable=true slideshow={"slide_type": ""}
def create_particles(particles):
    ''' Leegmaken en opnieuw aanmaken van deeltjes '''
    particles.clear()
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
```

#### Controleren op onderlinge botsingen

Om de botsingen van alle deeltjes goed te verwerken moeten we controleren welke paren deeltjes met elkaar moeten botsen en deze botsingen één keer uitvoeren. 


```{exercise}
:label: ex-recap-6
Leg uit hoe er in onderstaande code wordt voorkomen dat de botsing tussen twee deeltjes dubbel wordt uitgevoerd.
```

```{solution} ex-recap-6
De binnenste lus (for j in range(i+1, ...)) loopt voor elk deeltje i alleen langs de deeltjes ná i. Deeltje 0 wordt dus vergeleken met 1, 2, 3, …, maar deeltje 1 kijkt niet meer terug naar deeltje 0. Zo wordt elk paar deeltjes maar één keer gecontroleerd, en wordt een botsing nooit dubbel uitgevoerd.
```

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
```

#### Controleren op botsingen met wanden

Voor het bepalen of deeltjes botsen met de wanden maken we gebruik van de functie die we net hebben aangepast.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def handle_walls(particles):
    ''' botsing met wanden controleren voor alle deeltjes in volume '''
    for p in particles:
        box_collision(p)
```

#### Integreren in tijdstap

Nu moeten we alle functies op de juiste manier combineren om de simulatie een tijdstap te laten maken:

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def take_time_step(particles):
    for p in particles:
        p.update_position()
        
    handle_collisions(particles)
    handle_walls(particles)  

```

### Uitvoeren simulatie en tonen resultaat

Zoals aangegeven, kunnen we een animatie maken van de positie en snelheid als functie van de tijd, maar we kunnen ook het eindresultaat tonen en interpreteren:

```python
particles = [] #Maakt een lege lijst waar de deeltjes in komen.
create_particles(particles) #Vult de lijst met 40 deeltjes met willekeurige posities en snelheden (oefening 5).
for i in range(100):
    take_time_step(particles) #Voert 100 tijdstappen uit. Elke stap bewegen de deeltjes en worden botsingen afgehandeld.

plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal') #Zorgt dat 1 eenheid op de x-as even lang is als 1 eenheid op de y-as. Zo ziet de box er vierkant uit.
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)

for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0], p.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.show()
```

### Toevoegen animatie

Zoals gezegd: het kost veel meer rekenkracht om een animatie te maken over de tijd. Soms kan het wel helpen om te zien of de simulatie aan alle verwachtingen voldoet. 

```python
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=13); #Tekent alvast "niets", met lege lijsten voor x en y. Plot-object dat je later vult met posities.

def init():
    dot.set_data([], [])
    return dot, #Het allereerste beeld van de animatie

def update(frame): #Deze functie wordt voor elk beeldje van de film aangeroepen.
    take_time_step(particles) #Voert één tijdstap uit: alle deeltjes bewegen en botsen.
    dot.set_data([p.r[0] for p in particles], [p.r[1] for p in particles]) #Maakt een lijst met alle x-posities en een lijst met alle y-posities, en zet de stippen op die plekken.
    return dot,

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)
#Maakt de animatie:
#update wordt 100 keer aangeroepen (frames=100).
#init zorgt voor het startbeeld.
#blit=True tekent alleen opnieuw wat veranderd is
#interval=50 zet 50 milliseconden tussen twee beeldjes, dus 20 beeldjes per seconde.
HTML(ani.to_jshtml()) #Zet de animatie om naar een speler met play/pauze-knoppen
```

### Controle code

Om te controleren of onze code werkt passen we nu de code aan.

```{exercise}
:label: ex-recap-7
Voeg aan de simulatie een regel toe die voor elke tijdstap bepaalt wat de totale kinetische energie is voor alle deeltjes en neem deze waarde op in een array die bij elke tijdstap met één element groeit in lengte. Maak vervolgens een plot van de totale kinetische energie als functie van de tijd gedurende een simulatie van 100 tijdstappen.
```

```python tags=["NB2_ex7"]
# plotten van kinetische energie als functie van tijd

particles = []
energy_tot = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)
    # voeg de som van de kinetische energie in deze stap toe aan energy_tot 
    energy_tot.append(sum(p.kin_energy for p in particles))

# plot de figuur van de kinetische energie als functie van de tijd. 
tijd = np.arange(100) * DT # tijd bij elke stap
plt.figure()
plt.plot(tijd, energy_tot)
plt.xlabel('tijd')
plt.ylabel('totale kinetische energie')
plt.ylim(0, 1.2 * max(energy_tot)) # y-as vanaf 0, zodat een vlakke lijn ook vlak oogt
```

```python
#Exercise 8:
#de afwijking ten opzichte van 20 geplot:
energy_tot = np.array(energy_tot)
plt.figure()
plt.plot(tijd, energy_tot - energy_tot[0])
plt.xlabel('tijd')
plt.ylabel('E_kin - E_kin(start)')
plt.show()
```

```{exercise} 
:label: ex-recap-8
Als je heel nauwkeurig naar de waarde voor de totale kinetische energie kijkt, dan varieert deze toch. Zoom hiervoor goed in op de as voor de energie. Op welke energieschaal gebeurt dit en is de oorzaak?
```

```{solution} ex-recap-8
Zoals te zien is aan de grafiek die de afwijking ten opzichte van 20 plot hierboven, blijft de totale kinetische energie eigenlijk behouden. De energie schommelt op een schaal van ongeveer 10^-14, heel klein vergeleken met 20. Dat komt door afrondingsfouten: de computer rondt bij elke botsingsberekening het laatste cijfer af.
```


Voor simulaties waarbij de kans op botsingen heel groot is (richting vloeistof), is er een handige methode om de snelheid van je simulatie op te voeren.
In onderstaande code wordt daar een voorbeeld van gegeven.

```{code} python
def handle_collisions(particles):
    ignore_list = []
    for i, p1 in enumerate(particles):
        if p1 in ignore_list:
            continue
        for j, p2 in enumerate(particles):
            if p1 is p2:
                continue                
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                ignore_list.append(p2)
```

```{exercise} Controleren van beperkingen 🌶 
:label: ex-recap-10

Leg uit wat deze code precies doet:
De code loopt langs alle deeltjes en controleert voor elk deeltje of het met een ander deeltje botst. Als dat zo is, wordt de botsing uitgerekend en komt het andere deeltje op een negeerlijst. Deeltjes op die lijst worden in de rest van die tijdstap overgeslagen. Zo botst elk deeltje per tijdstap maar één keer, en schuift een eventuele tweede botsing door naar de volgende tijdstap (en botsingen met zichzelf worden eruit gefilterd). Dat scheelt rekenwerk als er veel botsingen zijn.

Maak een script waarbij twee deeltjes met dezelfde (absolute) snelheid op een derde deeltje afbewegen en tegelijk zouden botsen -> zie de codecel hieronder met aanduiding exercise 9 deel 1.
- Laat zien dat 'slechts' twee deeltjes een interactie met elkaar aan gaan.
Na de botsing (vanaf stap 47) is te zien dat enkel de snelheid van A en C zijn aangepast (precies omgedraaid), terwijl de snelheid van B gelijk blijft (B blijft stilstaan). In stap 46 (tijdens 'de botsing') wordt de snelheid van A gelijk aan 0. A heeft zijn snelheid dus aan B gegeven, zoals bij een gewone botsing tussen twee deeltjes. Daarna botst B met C, en in stap 47 nog een keer met A. De drie deeltjes botsen dus niet tegelijk, maar steeds per twee, na elkaar. Dus er gaan telkens maar twee deeltjes een interactie met elkaar aan.
- Leg uit waarom dat een acceptabele benadering is wanneer je veel deeltjes botsingen per tijdseenheid hebt.
De tijdstap is heel klein, dus de botsingen vinden extreem kort na elkaar plaats. Bij benadering zie je dat dan als een botsing tussen drie deeltjes. Bij elke botsing tussen twee deeltjes blijft energie en impuls behouden, dus de totale energie en impuls kloppen ook nog steeds. En twee deeltjes botsingen komen veel vaker voor dan drie deeltjes botsingen, dus bij veel botsingen is die kleine fout verwaarloosbaar.
- Voor wie een uitdaging wil: maak een grafiek met het aantal botsingen per tijdseenheid. Dit om bovenstaande benadering verder te verantwoorden.
De grafiek is geplot in de codecel met 'exercise 9 deel 2'.
De bovenstaande benadering is verantwoord, omdat:
Een botsing met drie deeltjes kan alleen als in één tijdstap meerdere botsingen gebeuren met hetzelfde deeltje. De grafiek laat zien dat er per tijdstap bijna altijd 0 of 1 botsing is, wat duidt op een botsing tussen twee deeltjes. Het overgrote deel van de botsingen is dus gewoon een botsing tussen twee deeltjes. Daarom maakt het nauwelijks uit dat de code drie-deeltjesbotsingen opsplitst in losse botsingen tussen paren.
```

```python
#Exercise 9 deel 1:
A = ParticleClass(m=1.0, v=[ V_0, 0], r=[-2, 0], R=RADIUS)
B = ParticleClass(m=1.0, v=[   0, 0], r=[ 0, 0], R=RADIUS)
C = ParticleClass(m=1.0, v=[-V_0, 0], r=[ 2, 0], R=RADIUS)
#Voor de afstand van A en C tot B heb ik 2 gekozen, omdat deze groter moet zijn dan 2R = 0,6. Anders overlappen A en C al met B bij de start, en bewegen ze niet eerst naar B toe.
#En de afstand moet niet te groot zijn. Anders duurt het veel stappen voordat ze botsen. En de deeltjes moeten niet buiten de box vallen (box van −5 tot 5).
drie = [A, B, C]

#A begint op afstand 2 van B. Ze raken elkaar als de afstand 2R = 2 × 0,3 = 0,6 is. A moet dus 2 − 0,6 = 1,4 afleggen.
#Per stap beweegt A: V_0 × DT = 1 × 0,03 = 0,03. (DT = 0.1 * RADIUS / V_0 met RADIUS = 0.3 en V_0 = 1)
#Dus het aantal stappen is ongeveer 1,4 / 0,03 = 47:
for stap in range(50): 
    for p in drie:
        p.update_position()
    handle_collisions(drie)
    print(stap, A.v, B.v, C.v)
#Vanaf stap 47 zijn de snelheden verandert, en kun je de snelheden van de deeltjes na de botsing aflezen.
```

```python
#Exercise 9 deel 2:

aantal_botsingen = 0

def particle_collision(p1: ParticleClass, p2: ParticleClass): #dezelfde paricle_collision functie als hiervoor.
    """ past snelheden aan uitgaande van overlap """
    global aantal_botsingen #global gebruiken, want je wilt de variabele gebruiken van buiten de functie, anders denkt Python dat het gaat om een nieuwe, lokale variabele.
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)
    if dot_product >= 0:
        return
    aantal_botsingen += 1 # wanneer de functie particle_collision doorloopt, wordt er een botsing geregistreerd, dus plus een botsing.
    distance_squared = np.dot(delta_r, delta_r)
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r

particles = []
create_particles(particles) #vult de lege lijst met 40 nieuwe deeltjes
botsingen = [] #Lege lijst waarin later per tijdstap het aantal botsingen bewaard wordt.
for i in range(1000): #100 tijdstappen
    voor = aantal_botsingen #Onthoudt de stand van de teller vóór deze tijdstap.
    take_time_step(particles) #één tijdstap
    botsingen.append(aantal_botsingen - voor) #De nieuwe stand min de oude stand geeft het aantal botsingen in deze tijdstap.

plt.plot(np.arange(1000) * DT, botsingen)
plt.xlabel('tijd')
plt.ylabel('aantal botsingen per tijdstap')
plt.show()
```

````{tip} Nog sneller
Er is een manier om je script nog sneller te maken. 
Die methode gaat wel voorbij aan wat we verwachten van eerstejaars, maar het idee is de moeite waard om te bekijken.
Bij $N$ deeltjes zou je $\frac{N(N-1)}{2}$ mogelijke botsingen moeten bekijken. 
Door gebruik te maken van een ignore list maak je die mogelijk aantal botsingen al een stuk minder.
Maar je zou ook er van uit kunnen gaan dat botsingen slechts plaats vinden met deeltjes die in de buurt zijn.
Als je een grid maakt en elk deeltje in een grid zet, hoeft elk deeltje slechts in de naastgelegen velden te "kijken" of daar een deeltje aanwezig is waarmee een botsing kan plaats vinden.

In onderstaande figuur is dat weergegeven. 
Het lichtrode deeltje heeft potentieel maar negen mogelijke botsingen. 
Dat script kan verder geoptimaliseerd worden door van links naar rechts per grid te lopen, dan hoeven zelfs niet alle velden bekeken te worden.

```{figure} ../figures/grid.png
:width: 50%
```

````


In de volgende notebooks maken we veelal gebruik van numpy functies.
In sommige gevallen is dat sneller, maar lang niet altijd.
Het is good-practice om na te gaan wat sneller is.
Aan de andere kant moet de tekst ook leesbaar blijven...

Als onderdeel om excellent te scoren verwachten we dat je een aantal checks tussendoor doet om code sneller te maken.
In onderstaande testcode, gemaakt door Josh Sleijfer wordt een van die functies getest.
Wat blijkt?
Voor "kleine" vectoren is het sneller om geen gebruik te maken van Numpy maar voor grotere vectoren wel!

```{code} python
import numpy as np
import time

L = 2                # lengte van de vector
repeats = 1_000_000  # aantal herhalingen

rnd_vec1 = np.random.rand(L, repeats)
 
# test numpy dot product
t0 = time.perf_counter()
for vec1 in rnd_vec1.T:
    dot = np.dot(vec1, vec1)
t1 = time.perf_counter()

print(f"Numpy: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

# test no numpy dot product 
t0 = time.perf_counter()
for vec1 in rnd_vec1.T:
    dot = vec1[0] * vec1[0] + vec1[1] * vec1[1] # + vec1[2] * vec1[2] + vec1[3] * vec1[3] # don't forget to adjust!
t1 = time.perf_counter()

print(f"No Numpy: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

# test fully vectorized 
t0 = time.perf_counter()
dot = np.sum(rnd_vec1[0] * rnd_vec1[0] + rnd_vec1[1] * rnd_vec1[1])
t1 = time.perf_counter()
print(f"Fully vectorized: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

```



## Brownian motion

Een van de bekendste voorbeelden van botsende deeltjes in de natuur is Brownian motion.
Fijn gemalen pollen in water lijken te dansen in willekeurige richting.
Dit komt doordat de pollen worden geraakt door watermoleculen die in alle richtingen bewegen.
Omdat de pollen veel zwaarder zijn dan watermoleculen, dus de beweging van de pollen is veel langzamer en minder "intens" dan die van de watermoleculen.
Dit proces van willekeurige beweging door botsingen met kleinere deeltjes wordt Brownian motion genoemd en kunnen we simuleren op basis van ons (premature) botsingsmodel.
Daarbij kunnen we ook gebruik maken van de zojuist geleerde manier van tracking van deeltjes, waarbij we een zowel het zware bolletjes als een enkel deeltje kunnen volgen.

Let op!
We bestuderen hier nog geen thermische effecten, deze opdrachten zijn met name bedoeld om beter te begrijpen hoe het botsingsmodel in elkaar zit.

Voor een theoretische achtergrond over Brownian motion, verwijzen we naar de [Feynman lectures on Physics](https://www.feynmanlectures.caltech.edu/I_41.html).

```{warning}
In dit notebook zitten delen waar ruimte is om code toe te voegen, maar waarbij je denkt... waarom dan?
In een latere opdracht moet je terug naar die cell en de juiste code toevoegen.
```

```python
import numpy as np
import matplotlib.pyplot as plt
```

```python tags=["NB2_init"]
# Maken van de ParticleClass

class ParticleClass:
    # Het maken van het deeltje
    def __init__(self, m, v, r, R, c):
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R  
        self.c = c

    # Het updaten van de positie, eventueel met zwaartekracht
    def update_position(self):
        self.r += self.v * dt #+ 1/2 * a * dt**2 -> voor zwaartekracht geldt a=g
              
    # Harde wand
    def boxcollision(self):
        if abs(self.r[0]) + self.R > Box_length: #x-richting
            self.v[0] = -self.v[0]                                  # Omdraaien van de snelheid
            self.r[0] = np.sign(self.r[0]) * (Box_length - self.R)  # Zet terug net binnen box                 
        if abs(self.r[1]) + self.R > Box_length: #y-richting
            self.v[1] = -self.v[1]     
            self.r[1] = np.sign(self.r[1]) * (Box_length - self.R) 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
```

```python tags=["NB2_init"]
# Aanmaken van de randvoorwaarden en initiele condities
Box_size_0 = 10
Box_length_0 = Box_size_0/2
Box_length = Box_length_0     # De grootte van de box kan wijzigen!

# Particles
dt = 0.1
particles = []
N = 40
v_0 = 1

dt = 0.04

# Aanmaken van deeltjes
for i in range(N-1):
    vx = np.random.uniform(-v_0,v_0)
    vy = np.random.choice([-1, 1])*np.sqrt(v_0**2-vx**2)        
    pos = Box_length_0*np.random.uniform(-1,1,2)
    particles.append(ParticleClass(m=1.0, v=[vx, vy], r = pos, R=.5,c='blue')) 

# Brownse beweging: één zwaar deeltje (m = 20, 20x zo zwaar als de blauwe deeltjes)
# in rust (v = [0, 0]) in het midden van de box (r = [0, 0]), straal 0.5
# rood gekleurd zodat het in de animatie te volgen is.
particles.append(ParticleClass(m=20.0, v=[0, 0], r = [0, 0], R=.5,c='red')) 

```

```{exercise} Brownian motion
:label: ex-brownian-1

Leg uit wat er in de laatste regel van bovenstaande script gebeurt.
Voeg voor deze regel goede metadata toe.
```

```{solution} ex-brownian-1
In de laatste regel wordt één extra deeltje aan de lijst toegevoegd: een zwaar rood deeltje. Het heeft massa 20 (20 keer zo zwaar als de blauwe), staat stil en begint precies in het midden van de box. De blauwe deeltjes botsen er steeds tegenaan. Daardoor gaat het rode deeltje langzaam en willekeurig bewegen. Dit is vergelijkbaar met de Brownse beweging die hierboven beschreven werd: een stuifmeelkorrel in water die wordt aangestoten door watermoleculen.
```


Er is een doos vol met deeltjes op willekeurige positie aangemaakt.
We willen kijken waar de deeltjes zijn terechtgekomen.
Hieronder staat dit weergegeven. 



```python
# Inspecteren van beginsituatie
plt.figure()

plt.xlabel('x')
plt.ylabel('y')

plt.xlim(-Box_length_0,Box_length_0)
plt.ylim(-Box_length_0,Box_length_0)


for particle, particle_object in enumerate(particles):
    plt.plot(particle_object.r[0],particle_object.r[1],color=particle_object.c,marker='.')
    plt.arrow(particle_object.r[0],particle_object.r[1], 
               particle_object.v[0],particle_object.v[1], 
               head_width=0.05, head_length=0.1, color='red')
plt.show()

```

```{exercise} 
:label: ex-brownian-2

Er staat ook code met comments ervoor, wat doet deze code? 
Check je antwoord door de comments weg te halen.
Hoe wordt er voor gezorgd dat de snelheid van elk deeltje gelijk is?
```

```{solution} ex-brownian-2
plt.arrow(...) tekent bij elk deeltje een rode pijl. De pijl begint op de positie van het deeltje (r[0], r[1]) en wijst in de richting van de snelheid (v[0], v[1]). De lengte van de pijl is de grootte van de snelheid. Hierdoor zie je welke kant elk deeltje op beweegt en hoe snel.
```

We gaan nu de functies van de simulatie weer aanroepen:

```python
# Het bepalen of er een botsing plaats vindt
def collide_detection(self, other):
    dx = self.r[0] - other.r[0]
    dy = self.r[1] - other.r[1]
    rr = self.R + other.R
    return  dx**2+dy**2 < rr**2 
        
def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)
    
    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
    
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r

def handle_collisions(particles):
    counter = 0 #het aantal botsingen begint bij 0.
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                counter += 1 # als deze functie doorlopen wordt vind er 1 botsing plaats, dus plus 1 botsing.
    return counter # geeft het aantal botsingen terug         

```

In onderstaande code geven we de code voor de simulatie en volgen we de positie van het zware deeltje. 

```python
# tracken van het zware deeltje
track_x = []
track_y = []

#tracken van het lichte deeltje
track_x2 = []
track_y2 = []

botsingen_13 = [] #geeft later het aantal botsingen per tijdstap en ik gebruik 13 om hem te onderscheiden van codecel hieronder.

for i in range(400):
    
    for p in particles:        
        p.update_position() # Update positie        
        p.boxcollision() # Wandbotsing werkt per deeltje
        
    aantal = handle_collisions(particles) #doorloopt handle_collisions en telt daarmee het aantal botsingen in 1 tijdstap. 

    botsingen_13.append(aantal)
    
    track_x.append(particles[N-1].r[0]) #Slaat de positie van het zware deeltje op. Dat is particles[N-1], het laatste deeltje in de lijst, omdat het als laatste is toegevoegd.
    track_y.append(particles[N-1].r[1])
 
    track_x2.append(particles[0].r[0])
    track_y2.append(particles[0].r[1])

plt.figure()
plt.plot(track_x,track_y,'r')
plt.plot(track_x2, track_y2, 'b', alpha=0.6)
plt.xlim(-Box_length_0, Box_length_0)
plt.ylim(-Box_length_0, Box_length_0)
plt.gca().set_aspect('equal')
plt.xlabel('x')
plt.ylabel('y')
plt.legend(['zwaar deeltje (m = 20)', 'licht deeltje (m = 1)'])
plt.show()
```

```python editable=true slideshow={"slide_type": ""} tags=["remove-input", "remove-output"]
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
from matplotlib.animation import FFMpegWriter


# ---- tracking arrays ----
track_x, track_y = [], []          # zwaar deeltje (bijv. particles[N-1])
track_x2, track_y2 = [], []        # tweede deeltje (bijv. particles[0])
botsingen = []

# ---- figure setup ----
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-Box_size_0/2, Box_size_0/2)
ax.set_ylim(-Box_size_0/2, Box_size_0/2)
ax.set_aspect('equal')

# alle deeltjes als rode punten
dots, = ax.plot([], [], 'ro', ms=18)

# de twee deeltjes extra benadrukken
heavy_dot, = ax.plot([], [], 'ko', ms=20)   # zwaar
light_dot, = ax.plot([], [], 'bo', ms=18)   # tweede (blauw)

# ---- NIEUW: lijnen voor de paden ----
heavy_path, = ax.plot([], [], 'k-', lw=1, alpha=0.8)
light_path, = ax.plot([], [], 'b-', lw=1, alpha=0.8)

def init(): #startbeeld
    dots.set_data([], [])
    heavy_dot.set_data([], [])
    light_dot.set_data([], [])
    heavy_path.set_data([], [])
    light_path.set_data([], [])
    return dots, heavy_dot, light_dot, heavy_path, light_path

def update(frame):
    counter = 0 #telt botsingen

    for p in particles: #Eén tijdstap: bewegen, wandbotsingen en botsingen tussen deeltjes.
        p.update_position()
        p.boxcollision()

    handle_collisions(particles)

    botsingen.append(counter)

    # ---- track punten ----
    track_x.append(particles[N-1].r[0])
    track_y.append(particles[N-1].r[1])

    track_x2.append(particles[0].r[0])
    track_y2.append(particles[0].r[1])
    #Slaat de huidige posities van het zware en het lichte deeltje op.
    
    # ---- update alle deeltjes ----
    xs = [p.r[0] for p in particles]
    ys = [p.r[1] for p in particles]
    dots.set_data(xs, ys)
    #Zet alle deeltjes op hun nieuwe positie.

    # ---- update de 2 highlights ----
    heavy_dot.set_data([track_x[-1]], [track_y[-1]])
    light_dot.set_data([track_x2[-1]], [track_y2[-1]])
    #Zet de twee gemarkeerde stippen op hun nieuwste positie. [-1] betekent het laatste element van de lijst.

    # ---- NIEUW: update de paden ----
    heavy_path.set_data(track_x, track_y)
    light_path.set_data(track_x2, track_y2)
    #Tekent de paden met alle tot nu toe opgeslagen posities.

    return dots, heavy_dot, light_dot, heavy_path, light_path #Geeft terug wat veranderd is.

ani = FuncAnimation(fig, update, frames=400, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())


# writer = FFMpegWriter(
#     fps=30,
#     metadata=dict(artist='Jij'),
#     bitrate=5000
# )

# ani.save("deeltjes_hd.mp4", writer=writer, dpi=200)
ani.save("deeltjes.gif", writer="pillow", fps=20)
```

```{exercise} Brownian motion in beeld
:label: ex-brownian-3
- Draai de simulatie een keer en bestudeer de output.
- Voeg zelf een tweede tracking toe van een licht deeltje en verbeter de plot.
- Wat zijn overeenkomsten en verschillen tussen de beweging van de twee deeltjes?
- Wat valt je op als je de simulatie een aantal keer runt?
```

```{solution} ex-brownian-3
De tweede tracking is toegevoegd.
Overeenkomsten: beide deeltjes bewegen in rechte stukjes, en veranderen alleen van richting bij een botsing. En beide paden zijn willekeurig.

Verschillen: Het lichte deeltje beweegt snel, legt een lange weg af en schiet door de hele box. Het pad bestaat uit lange rechte lijnen met scherpe hoeken.
Het zware deeltje beweegt veel langzamer en blijft in de buurt van het midden en het pad bestaat uit kleine lijntjes. 

Elke run geeft een ander pad en een andere eindpositie, omdat de lichte deeltjes steeds willekeurig worden neergezet. De afstand die het zware deeltje aflegt verschilt per run, maar is altijd veel kleiner dan die van het lichte deeltje. Dus de overeenkomsten en verschillen blijven behouden elke keer als je de simulatie runt.
```


We zouden gevoel willen krijgen voor het aantal botsingen dat per tijdseenheid plaatsvindt. 
Elke keer dat er een botsing plaatsvindt, zou de counter met 1 omhoog moeten gaan.
Idealiter wordt het aantal botsingen opgeslagen in een array zodat je het aantal botsingen als functie van de tijd kunt weergeven.

```{exercise}
Pas bovenstaand idee toe in de eerder gemaakte code.
Plot hieronder het aantal botsingen als functie van de tijd.
```

```python
tijd = np.arange(len(botsingen_13)) * dt #geeft de tijd bij elke stap

#figuur maken
plt.figure()
plt.plot(tijd, botsingen_13)
plt.xlabel('tijd')
plt.ylabel('aantal botsingen per tijdstap')
plt.show()
```

```{warning} 🌶 Let op!
:icon: false
De onderstaande opdrachten vallen buiten de stof maar tellen mee als je excellent wilt behalen.
```

In zulke fysica modellen is de afgelegde weg (afstand tussen begin en eindpunt) van belang.
Deze afgelegde weg zegt iets over de snelheid van difussie.
Idealiter bekijken we een histogram.
Maar voor een histogram hebben we veel deeltjes nodig.



```{exercise} Afgelegde weg 🌶
:label: ex-brownian-4

- Maak een simulatie met 361 deeltjes, waarvan 1 zwaar deeltje.
- Houd rekening met de boxgrootte, deze moet mee schalen!
- Maak een histogram van de afgelegde weg voor alle deeltjes. 
- Geef de afgelegde weg van het grote deeltje duidelijk aan.
```


```python tags=["NB2_brownian_distance_histogram"] editable=true slideshow={"slide_type": ""}
N_14 = 361                                    # aantal deeltjes

# box mee laten schalen: elk deeltje moet evenveel ruimte houden als eerst
oppervlak_per_deeltje = Box_size_0**2 / 40 # oude box: 10*10 / 40 deeltjes = 2.5 per deeltje
oppervlak_14 = N_14 * oppervlak_per_deeltje # benodigd oppervlak: 361 * 2.5 = 902.5
Box_size_14 = np.sqrt(oppervlak_14) # zijde van de nieuwe box: √902.5 ≈ 30
Box_length = Box_size_14 / 2 #halve zijde                      

# deeltjes aanmaken: 360 lichte en 1 zwaar deeltje (als laatste)
particles_14 = []
for i in range(N_14 - 1):
    vx = np.random.uniform(-v_0, v_0) #x snelheid deeltje (willekeurig gekozen tussen -v_0 en v_0)
    vy = np.random.choice([-1, 1]) * np.sqrt(v_0**2 - vx**2) #y snelheid deeltje (door Pythagoras en willekeurige richting)
    pos = Box_length * np.random.uniform(-1, 1, 2) #positie van een deeltje (willekeurig gekozen binnen de box)
    particles_14.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=.5, c='blue')) #lichte deeltjes worden 1 voor 1 toegevoegd aan particles_14 met hun eigen snelheid en positie.
particles_14.append(ParticleClass(m=20.0, v=[0, 0], r=[0, 0], R=.5, c='red')) #zware deeltje wordt aan het eind toegevoegd aan particles_14

# beginposities onthouden (.copy(), anders verandert de beginpositie mee)
begin = np.array([p.r.copy() for p in particles_14])

# simulatie draaien
for i in range(400): #400 tijdstappen
    for p in particles_14: #elke tijdstap wordt de positie aangepast van ieder deeltje. En gekeken of er botsingen met met de wand plaatsvinden, dan wordt de snelheid aangepast.
        p.update_position()
        p.boxcollision()
    handle_collisions(particles_14) #handelt de botsingen tussen deeltjes voor elke tijdstap

# afgelegde weg = afstand tussen begin- en eindpunt, per deeltje
afstand = np.array([]) #array, zodat je later met [:-1] en [-1] kan werken
for i in range(N_14):
    dx = particles_14[i].r[0] - begin[i][0] # verschil in x
    dy = particles_14[i].r[1] - begin[i][1] # verschil in y
    afstand = np.append(afstand, np.sqrt(dx**2 + dy**2)) # Pythagoras

afstand_licht = afstand[:-1] # alle lichte deeltjes (alle deeltjes, min het laatste deeltje)
afstand_zwaar = afstand[-1] # het zware deeltje (laatste in de lijst)

# histogram
plt.figure()
plt.hist(afstand_licht, bins=30, color='blue', alpha=0.6, label='lichte deeltjes (m = 1)')
plt.axvline(afstand_zwaar, color='red', linewidth=3, label=f'zwaar deeltje (m = 20): {afstand_zwaar:.2f}')
plt.xlabel('afgelegde weg (afstand begin-eind)')
plt.ylabel('aantal deeltjes')
plt.title('Afgelegde weg na 400 tijdstappen')
plt.legend()
plt.show()
```

En nu we toch bezig zijn met twee verschillende deeltjes.... 

We kunnen twee "groepen" van deeltjes aanmaken, elk  met een andere massa. Als we dan de zwaartekracht aan zetten, dan zouden we verwachten dat de lichtere deeltjes boven komen "drijven".

```{exercise} Onderzoek dit vermoeden 🌶
- maak daartoe de box 2x zo hoog als breed
- verdubbel het totaal aantal deeltjes
- zet een artificieel grote zwaartekracht aan
```

```python
# box: 2x zo hoog als breed
Box_breedte = 10
Box_hoogte = 20

# kunstmatig grote zwaartekracht (alleen naar beneden)
g = 0.2
a = np.array([0, -g])

# twee groepen: samen 80 deeltjes (2x zoveel als eerst)
N_licht = 40
N_zwaar = 40
m_licht = 1.0
m_zwaar = 5.0

def maak_deeltje(m, kleur):
    vx = np.random.uniform(-v_0, v_0)
    vy = np.random.choice([-1, 1]) * np.sqrt(v_0**2 - vx**2)
    x = np.random.uniform(-Box_breedte/2 + 0.5, Box_breedte/2 - 0.5)
    y = np.random.uniform(-Box_hoogte/2 + 0.5, Box_hoogte/2 - 0.5)
    return ParticleClass(m=m, v=[vx, vy], r=[x, y], R=.5, c=kleur) #elk deeltje een snelheid en plaats geven

particles_15 = []
for i in range(N_licht): 
    particles_15.append(maak_deeltje(m_licht, 'blue')) #40 lichte deeltjes aanmaken en toevoegen aan particles_15
for i in range(N_zwaar):
    particles_15.append(maak_deeltje(m_zwaar, 'red')) #40 zware deeltjes aanmaken en toevoegen aan particles_15

def wandbotsing_15(p): #terugkaatsen van de wand
    if abs(p.r[0]) + p.R > Box_breedte/2: # linker- of rechterwand (zelfde formule als eerder, alleen nu zit er een verschil in box breedte en hoogte.
        p.v[0] = -p.v[0]
        p.r[0] = np.sign(p.r[0]) * (Box_breedte/2 - p.R)
    if abs(p.r[1]) + p.R > Box_hoogte/2: # boven- of onderwand
        p.v[1] = -p.v[1]
        p.r[1] = np.sign(p.r[1]) * (Box_hoogte/2 - p.R)

# gemiddelde hoogte van elke groep bijhouden per tijdstap
hoogte_licht = []
hoogte_zwaar = []

for i in range(3000): #3000 tijdstappen
    for p in particles_15:
        p.v += a * dt # zwaartekracht verandert de snelheid
        p.r += p.v * dt # positie bijwerken
        wandbotsing_15(p)
    handle_collisions(particles_15)

    hoogte_licht.append(np.mean([p.r[1] for p in particles_15 if p.m == m_licht])) #de gemiddelde hoogte van alle lichte deeltjes berekenen voor elke tijdstap
    hoogte_zwaar.append(np.mean([p.r[1] for p in particles_15 if p.m == m_zwaar])) #de gemiddelde hoogte van alle zware deeltjes berekenen voor elke tijdstap

# figuur 1: eindsituatie in de box
plt.figure()
for p in particles_15:
    plt.plot(p.r[0], p.r[1], 'o', color=p.c, ms=8) #plot de eindpositie voor elk deeltje (want plot staat na de for-loop van 3000 tijdstappen, dus na de simulatie)
plt.xlim(-Box_breedte/2, Box_breedte/2)
plt.ylim(-Box_hoogte/2, Box_hoogte/2)
plt.gca().set_aspect('equal')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Eindsituatie (blauw: m = 1, rood: m = 5)')
plt.show()

# figuur 2: gemiddelde hoogte van beide groepen in de tijd
tijd = np.arange(len(hoogte_licht)) * dt #per tijdstap geeft het de gepaseerde tijd (3000 tijdstappen)
plt.figure()
plt.plot(tijd, hoogte_licht, 'b', label='lichte deeltjes (m = 1)')
plt.plot(tijd, hoogte_zwaar, 'r', label='zware deeltjes (m = 5)')
plt.xlabel('tijd')
plt.ylabel('gemiddelde hoogte y')
plt.legend()
plt.show()

```

```python
#Conclusie exercise 15
#het vermoeden klopt. 
#Bij de start zijn beide groepen willekeurig verdeeld en ligt hun gemiddelde hoogte rond 0. 
#Na een tijdje zakken de zware deeltjes naar de bodem (rond de −5), terwijl de lichte deeltjes hoger blijven (rond de +1), zie de grafiek. 
#De lichte deeltjes drijven dus boven.
```

```python

```
