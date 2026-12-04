# NB 3: Druk, temperatuur en energie

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```

## Doelen

Om het gedrag van een gas beter te begrijpen moeten we de microscopische eigenschappen van ons model (zoals massa, snelheid, impuls en energie per deeltje) nu verbinden aan de macroscopische eigenschappen van het systeem (zoals druk en temperatuur). We gaan ons model dus uitbreiden met code om deze macroscopische eigenschappen te berekenen.

Eerst nemen we alle delen over van de code die we opnieuw moeten gebruiken:
- class voor particles
- functies voor detecteren botsingen
- toelichten van een snellere manier voor de simululatie.

Daarna voegen we de code toe voor de nieuwe macroscopische eigenschappen:
- een functie schrijven voor de temperatuur
- een functie schrijven voor de druk

En dan maken we een simulatie, controleren we de resultaten en verbeteren we eventueel de code. 

## Externe bronnen
Bij het maken van deze module kun je de Feynman lectures on Physics erg goed gebruiken. We bevelen aan:
- [The Kinetic Theory of Gases](https://www.feynmanlectures.caltech.edu/I_39.html) voor het afleiden van de druk, en het botsingsmodel.

## Laden van alle code die we al ontwikkeld hebben

Eerst roepen we de juiste pakketten van Python aan en bepalen we de waardes van de constanten van onze simulatie.
<!-- #endregion -->

```python tags=["NB3_init"]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

BOX_SIZE_0 = 10                # Hoogte en lengte startvolume
N = 40                         # Aantal deeltjes
V_0 = 1                        # Startsnelheid van deeltjes
RADIUS = 0.3                   # Straal van moleculen
DT = 0.1 * RADIUS / V_0        # Tijdstap om geen botsing te missen
```

<!-- #region tags=[] -->
De klasse voor de gasmoleculen en de functies voor hun onderlinge interactie:
<!-- #endregion -->

```python tags=["NB3_init"]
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
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    dx = p1.r[0] - p2.r[0]
    dy = p1.r[1] - p2.r[1]
    rr = p1.R + p2.R
    return  dx**2+dy**2 < rr**2 

def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)

    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return #Voor >=0 bewegen de deeltjes van elkaar af -> return wordt uitgevoerd: de functie stopt, en de snelheden veranderen niet.

    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r
```

<!-- #region tags=[] -->
Het volume met de 'oude' randvoorwaarden. Dit zijn niet de randvoorwaarden van het vorige werkblad, maar de randvoorwaarden die je eerder hebt gebruikt. Hierbij botsen de deeltjes elastisch met de wanden van het volume. 
<!-- #endregion -->

```python tags=["NB3_init"]
def box_collision(particle: ParticleClass):
    ''' botsing met harde wanden '''
    if abs(particle.r[0]) + particle.R > BOX_SIZE_0/2: 
        particle.v[0] = -particle.v[0]                                        # Omdraaien van de snelheid
        particle.r[0] = np.sign(particle.r[0]) * (BOX_SIZE_0/2 - particle.R)  # Zet terug net binnen box                 
    if abs(particle.r[1]) + particle.R > BOX_SIZE_0/2: 
        particle.v[1] = -particle.v[1]     
        particle.r[1] = np.sign(particle.r[1]) * (BOX_SIZE_0/2 - particle.R) 
```

<!-- #region tags=[] -->
Het uitvoeren en samennemen van deze functies over een lijst met deeltjes:
<!-- #endregion -->

```python tags=["NB3_init"]
def create_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes  in lijst """
    particles.clear()
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2) #willekeurige positie van deeltje waarbij het volledige deeltje nog in de box zit (vandaar dat de straal ervan wordt gehaald)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))

# note dat deze handle_collisions functie anders is dan we gedaan in brownian motion
# controleer zelf welke van de twee functies sneller is (wat, zoals gezegd, sterk afhangt van het aantal deeltjes!)

#versie 1
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])

# andere versie: met een negeerlijst (uit oefening 9, NB2)
# versie 2
# def handle_collisions_ignore(particles):
#     """ botsingen afhandelen, deeltjes die al gebotst hebben overslaan """
#     ignore_list = []
#     for i, p1 in enumerate(particles):
#         if p1 in ignore_list:
#             continue # p1 heeft al gebotst: overslaan
#         for j, p2 in enumerate(particles):
#             if p1 is p2:
#                 continue # deeltje niet met zichzelf vergelijken
#             if collide_detection(particles[i], particles[j]):
#                 particle_collision(particles[i], particles[j])
#                 ignore_list.append(p2) # p2 heeft gebotst: later overslaan

def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst """
    for p in particles:
        box_collision(p)

# de eigenlijke stappen in de simulatie
def take_time_step(particles):
    """ zet tijdstap voor een lijst deeltjes en verwerk alle botsingen onderling en met wanden """
    for p in particles:
        p.update_position()
    handle_collisions(particles)
    handle_walls(particles)  

```

```python
#code om te testen welke van de bovenstaande codes, aangeduid met versie 1 en 2, het snelste is
#om te testen heb ik de ene versie uitgezet, zodat ik de tijd die de andere versie nodig heb kan meten (en andersom)
# import time

# particles = []
# create_particles(particles)
# start = time.time()                     # starttijd onthouden
# for i in range(400):
#     for p in particles:
#         p.update_position()
#     handle_collisions(particles)
#     handle_walls(particles)
# tijd = time.time() - start            # verstreken tijd

# print(tijd, 's')

#Hieruit volgt dat versie 1 het snelste is. Dus de andere heb ik uitgezet.
```

<!-- #region tags=[] -->
Laten we controleren of de deeltjes gemaakt zijn en of ze allemaal een snelheid hebben:
<!-- #endregion -->

```python tags=[]
particles = []
create_particles(particles)

plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal')
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0], p.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.plot(particles[0].r[0],particles[0].r[1], 'r.', ms=25)
plt.show()
#De beginposities van elk deeltje wordt geplot.
#De cellen ervoor definiëren alleen functies, maar de functies worden nog niet uitgevoerd. 
#Dus er worden nog geen tijdstappen gezet.
```

<!-- #region tags=[] -->
We hebben het eerste deeltje rood gemaakt zodat je daadwerkelijk kunt zien dat deze beweegt.
<!-- #endregion -->

## Het draaien van een eerste simulatie ter controle

Laten we het eerst zo eenvoudig mogelijk maken en controleren of het lukt om honderd tijdstappen te zetten met de hierboven gedefinieerde functies. 
Als resultaat beperken we ons tot het plotten van de posities van de deeltjes en hun snelheden.

```python tags=[]

# doorlopen van de simulatie
for i in range(100):
    take_time_step(particles)

# plotten van de positie van de deeltjes en hun snelheid als vector
plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal')
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)

for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0], p.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.plot(particles[0].r[0],particles[0].r[1], 'r.', ms=25)
plt.show()
#Nu wordt de eindpositie geplot: want er worden 100 tijdstappen doorlopen.
```

## Temperatuur

Het boek behandelt de microscopische formules helemaal niet, maar de thermische energie van een gas is niets anders dan de statistisch gemiddelde kinetische energie van de deeltjes waaruit het gas bestaat. Nu is er van alles te zeggen over deze statistiek, maar voor nu gaan we daar even aan voorbij. Dat is onderwerp van het volgende werkblad.

De temperatuur wordt gegeven door:

$$
    \frac{f}{2}kT=\frac{1}{2}m\left<v^2\right>
$$

Hierbij is 

- $k$ de constante van Boltzmann ($1.380649\times10^{-23} \mathrm{ JK}^{-1}$)
- $f$ het aantal vrijheidsgraden (het aantal dimensies waarin het gas kan bewegen)
- $T$ de temperatuur (in $\mathrm{kelvin}$)
- $m$ de massa van de deeltjes (in $\mathrm{kg}$)
- $v$ de snelheid van de deeltjes (in $\mathrm{ms}^{-1}$)

```{exercise} Temperatuurfunctie
:label: ex-drukdremp-1

Schrijf een functie die de temperatuur van het gas in onze simulatie bepaalt:
```

```python tags=["NB3_tempfun"]
# omrekenfactoren van simulatie-eenheden naar SI-eenheden, met dezelfde waarde als het vorige NB.
massa_eenheid = 28 * 1.66054e-27 # 1 massa-eenheid = massa N2-molecuul [kg]
snelheid_eenheid = 417 # 1 snelheidseenheid [m/s]
lengte_eenheid = 1e-9 # 1 lengte-eenheid = 1 nm [m]
tijd_eenheid = lengte_eenheid / snelheid_eenheid # 1 tijdseenheid [s], ongeveer 2.4e-12 s

def temperature(particles) -> float:
    temp = 0.0 
    k = 1.380649e-23 # constante van Boltzmann [J/K]
    f = 2 # aantal vrijheidsgraden (2D-simulatie)
    
    # kinetische energie per deeltje in joule: < 1/2 * m[kg] * v[m/s]^2 >
    E_kin = []
    for p in particles:
        m = p.m * massa_eenheid # massa omrekenen naar kg
        v = p.v * snelheid_eenheid # snelheid omrekenen naar m/s
        E_kin.append(0.5 * m * np.dot(v, v))
    E_kin_gem = np.mean(E_kin) # gemiddelde kinetische energie [J], want de <...> staan voor gemiddeld.
    
    # (f/2) * k * T = < 1/2 * m * v^2 >  ->  T = 2 * < 1/2 * m * v^2 > / (f * k)
    temp = 2 * E_kin_gem / (f * k)
    return temp
```

<!-- #region tags=[] -->
```{exercise} Temperatuurplot
:label: ex-druktemp-2

Gebruik deze functie om een simulatie te maken waarin je de temperatuur als functie van de tijdstap voor 100 tijdstappen plot.
```
<!-- #endregion -->

```python tags=["NB3_check_const_temp"]
# ruimte voor uitwerking

particles = []
temperatures = np.zeros(100, dtype=float)
times = np.linspace(1, 100, 100)
times_s = times * DT * tijd_eenheid # stapnummer * tijd per stap -> seconden

create_particles(particles)
for i in range(100): #100 tijdstappen
    take_time_step(particles)
    # vastleggen van temperatuur per tijdstap
    temperatures[i] = temperature(particles) # temperatuur (van het gas) van deze tijdstap op plek i zetten

plt.figure()
plt.xlabel('Time (s)')
plt.ylabel('Temperature (K)')
# plotten van tijd tegen temperatuur
plt.plot(times_s, temperatures)
plt.show()
```

<!-- #region tags=[] -->
```{exercise}
:label: ex-druktemp-3

De assen moeten natuurlijk ook eenheden hebben.
In een vorige module heb je de vermenigvuldigingsfactoren en eenheden bij de constanten van deze simulatie bepaald.
- Breid de berekening uit, zodat de eenheden kloppen bij het model dat we probeerden weer te geven.
```
<!-- #endregion -->

## Druk

De druk van een gas is lastiger te berekenen dan de temperatuur.
Het is letterlijk de druk van de gasmoleculen tegen de wanden van het volume. 

$$ 
    P = \frac{F}{A} \stackrel{2D}{=} \frac{F}{l} = \frac{dp / dt}{l} \approx \frac{\Delta p}{l\Delta t} 
$$

Hierbij is:

- $P$ de druk (hoofdletter om te onderscheiden t.o.v. impuls)
- $A$ het oppervlak van de wand (voor de 3D situatie)
- $l$ de lengte van de wand (voor de 2D situatie)
- $p$ de impuls van het gasdeeltje

In de laatste stap hebben we de afgeleide vervangen door het verschil over een tijdstap, omdat die informatie makkelijk uit onze simulatie te halen is.
Om de druk op de wand te bepalen, moeten we dus de verandering van de impuls van de wand bepalen.
In het Nederlands wordt de verandering van impuls ook wel 'stoot' genoemd.
Onhandig is dat de Engelse term hiervoor 'impulse' is.

De wand in ons experiment staat natuurlijk stil, maar ook hier geldt de wet van behoud van impuls (let op: dit is de Nederlandse impuls, die in het Engels 'momentum' heet).
We kunnen dus kijken naar de verandering van impuls van de moleculen op het moment dat deze botsen met de wand.
Daarvoor maken we een nieuwe versie van de functie `handle_walls` die voor het afhandelen van deze botsing wordt aangeroepen.

We kiezen ervoor om de botsingen met de wanden hierbij te splitsen in twee functies: eentje voor de verticale wanden en een voor de horizontale wanden.
Dat lijkt nu nog wat overdreven, maar als het model straks verder wordt uitgebreid houdt dit de code het meest overzichtelijk.


```{note}
Let op het gebruik van variabelen en het gebied waarbinnen ze gelden (genaamd 'scope'). In de functie `handle_walls` wordt gebruik gemaakt van een variabele `p`. Deze variabele heeft alleen een waarde binnen de functie. Als je de variabele `p` buiten de functie `handle_walls` aanroept wordt daar een nieuw geheugenadres voor gereserveerd met een waarde die niet gerelateerd is met de waarde binnen de functie `handle_walls`. Als je wil dat die waarde buiten en binnen de functie dezelfde is, dan moet je dit aan Python uitleggen. Het benoemen van een variabele met het keyword `global` zorgt hiervoor.

Programmeurs proberen het aantal globale variabelen te reduceren tot een minimum. Bij grote programma's wordt het aantal variabelen namelijk snel onoverzichtelijk. We komen hier in een later werkblad op terug. 
```

```python tags=["NB3_init_ex4"]
#startwaardes, er zijn nog geen deeltjes tegen de wand gebotst en de druk is nog niet uitgerekend.
impulse_outward = 0.0 #totale impuls die de deeltjes in één tijdstap naar buiten op de wanden overdragen
pressure = 0.0

def top_down_collision(particle: ParticleClass):
    global impulse_outward #global omdat de functie de teller van buiten de functie verandert
    if abs(particle.r[1]) + particle.R > BOX_SIZE_0 / 2:                       # bepaal of deeltje buiten de doos is
        particle.r[1] = np.sign(particle.r[1]) * (BOX_SIZE_0/2 - particle.R)   # zet deeltje terug in de doos
        impulse_outward += abs(particle.momentum[1]) * 2                       # impuls = 2x momentum (impuls die de wand krijgt: de impuls van het deeltje verandert dan van +m·v naar −m·v, dus met 2·m·v -> die impuls geeft het deeltje aan de wand.
        particle.v[1] *= -1                                                    # spiegel de snelheid
    
def left_right_collision(particle: ParticleClass):
    global impulse_outward
    if abs(particle.r[0]) + particle.R > BOX_SIZE_0 / 2:
        particle.r[0] = np.sign(particle.r[0]) * (BOX_SIZE_0/2 - particle.R)
        impulse_outward += abs(particle.momentum[0]) * 2
        particle.v[0] *= -1
    
def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst en bepaling druk """
    global pressure, impulse_outward       # om pressure buiten de functie te kunnen gebruiken
    impulse_outward = 0.0 #Zet de teller aan het begin van elke tijdstap op 0. Zo meet je alleen de impuls van deze tijdstap.
    for p in particles:
        left_right_collision(p)
        top_down_collision(p)
    pressure = (impulse_outward) / (4 * BOX_SIZE_0 * DT)  # omtrek volume is oppervlak (2D sim)
    #impulse_outward / DT is de totale impuls per tijd, dus de kracht op de wanden.
    #4 * BOX_SIZE_0 is de totale lengte van de wanden (de omtrek van het vierkant: 4 zijden van 10).

```

<!-- #region tags=[] -->
```{exercise}
:label: ex-druktemp-4
Maak nu een simulatie waarin je de druk als functie van de tijd toont gedurende 100 tijdstappen.

Je zal zien dat deze grafiek niet een mooie vlakke vorm zal hebben.
Wat zou je als verklaring hiervoor geven?

Antwoord: De druk wordt per tijdstap gemeten. In de meeste stappen botst er geen deeltje tegen een wand, dus is de druk 0. Botst er wel een deeltje, dan geeft dat een hoge piek. Met maar 40 deeltjes zijn er te weinig wandbotsingen voor een constante druk. In een echt gas zijn er zoveel deeltjes, dat er elke tijdstap ongeveer evenveel wandbotsingen zijn, waardoor de druk constant is. 
```


<!-- #endregion -->

```python tags=["NB3_plot_pres"]
particles = []
pressures = np.zeros(100, dtype=float)
times = np.linspace(1, 100, 100)

create_particles(particles) #vult de lege lijst particles met 40 nieuwe deeltjes, zie functie create_particles
for i in range(100):
    take_time_step(particles) # 1 tijdstap: bewegen, botsen, wanden (handle_walls rekent de druk uit)
    pressures[i] = pressure # druk van deze tijdstap opslaan op plek i

plt.figure()
plt.xlabel('Time [step]')
plt.ylabel('Pressure [a.u.]')

plt.plot(times, pressures, '-r')

plt.show()

```

<!-- #region tags=[] -->
## Verbeteren van code: middelen

De grafiek voor de druk bestaat uit een achtergrond op de waarde 0 en daarop een serie scherpe pieken.
Een piek komt overeen met een tijdstap waar er toevallig een atoom met de wanden botst.
Om deze grafiek meer constant te maken kunnen we het aantal deeltjes sterk verhogen door een veel groter volume te modelleren, maar dat kost ons veel meer rekenkracht.

```{exercise}
:label: ex-druktemp-5
Probeer bovenstaande simulatie uit te voeren met 400 deeltjes, vergeet niet je volume ook aan te passen (wat zou anders het gevolg zijn -> samen zouden de 400 deeltjes meer oppervlak innemen dan de box groot is, dan passen ze niet in de box).

Klaar?
Zet je initiële waarden weer terug.
```
<!-- #endregion -->

```python tags=[]
N = 400 #aantal deeltjes veranderen van 40 naar 400 (10x zoveel)

# box mee laten schalen: elk deeltje evenveel ruimte als eerst
oppervlak_per_deeltje = 10**2 / 40 # oude box: 10*10 / 40 = 2.5
BOX_SIZE_0 = np.sqrt(N * oppervlak_per_deeltje) # nieuwe zijde: wortel van (400*2.5) (is ongeveer 32)

#simulatie uitvoeren met 400 deeltjes en aangepast volume
particles = []
pressures = np.zeros(100, dtype=float)
times = np.linspace(1, 100, 100)

create_particles(particles)
for i in range(100):
    take_time_step(particles)
    pressures[i] = pressure

plt.figure()
plt.xlabel('Time [step]')
plt.ylabel('Pressure [a.u.]')
plt.plot(times, pressures, '-r')
plt.show()

# initiële waarden weer terugzetten
N = 40
BOX_SIZE_0 = 10

#valt op dat er veel minder stappen met druk 0 zijn!!
```

Een goedkoper alternatief bestaat uit het middelen van de druk over de tijd.
Fysisch is daar geen echte reden voor, maar ook meetinstrumenten in het laboratorium bepalen hun meetwaarde gedurende een tijdsinterval om hun ruis te verlagen. 

In de code doen we dit door de druk in de $i$-de tijdstap ($P_i$) niet volledig te laten bepalen door de druk tijdens de tijdstap waarin de simulatie plaatsvindt ($P$), maar door de druk in de vorige tijdstap ($P_{i-1}$) mee te nemen. 

$$ 
    P_{i} = \alpha * P + (1-\alpha) * P_{i-1}
$$

Door de factoren op deze manier netjes te kiezen, verandert de netto waarde voor de druk niet want voor $|\alpha| < 1$ geldt:

$$ 
    \sum_{i=0}^{\infty}(\alpha^k)(1-\alpha) =  \frac{1}{1-\alpha}(1-\alpha) = 1 
$$ (int_norm)

Merk op dat een waarde $\alpha=1$ ons weer terugbrengt bij een simulatie voor de druk zonder exponentieel voortschrijdend gemiddelde.
Daarbij, kleine waarden voor $\alpha$ (0.01-0.1) leveren sterke demping op.
Het signaal wordt 'smooth' maar reageert traag op veranderingen in de echte druk. 
Voor grotere waarden voor $\alpha$ geldt dat er weinig demping is.

```python
def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst en gemiddeld bepaling druk """
    global pressure, impulse_outward # om pressure buiten de functie te kunnen gebruiken
    impulse_outward = 0.0
    for p in particles:
        left_right_collision(p)
        top_down_collision(p)    
    alpha = 0.1
    pressure = alpha * impulse_outward / (4 * BOX_SIZE_0 * DT) + (1-alpha) * pressure # omtrek volume is oppervlak (2D sim)
```

```{exercise}
Kopieer nu je code voor de simulatie waarin je de druk als functie van de tijd hebt geplot naar onderstaand veld en voer de simulatie nogmaals uit met de nieuwe definitie voor de functie `handle_walls`.
```

```python
particles = []
N_steps = 500 
pressures = np.zeros(N_steps, dtype=float)

times = np.linspace(1, N_steps, N_steps)

create_particles(particles)

pressure = 0.0 # gemiddelde druk bij de start op 0 zetten

for i in range(N_steps):
    take_time_step(particles) # 1 tijdstap: de nieuwe handle_walls middelt de druk
    pressures[i] = pressure # gemiddelde druk van deze tijdstap opslaan

plt.figure()
plt.xlabel('Time [step]')
plt.ylabel('Pressure [a.u.]')
plt.plot(times, pressures, '-r')
plt.show()

# in de figuur kun je zien dat de druk schommelt tussen de 0.1 en 0.6, dus het midden ligt rond de 0.3. Uitrekenen door:
print("gemiddelde druk:", np.mean(pressures[50:])) #De [50:] laat de eerste 50 stappen weg. Daar loopt de druk nog op vanaf 0, en die maken dus het gemiddelde te laag.
```

Met de middeling kun je beter zien wat de gemiddelde waarde voor de druk in dit systeem is. Als dit voor jouw simulatie lastig is kan je de factor `alpha` aanpassen in de functie 'handle_walls`, zodat je over een langere periode het gemiddelde neemt. Hou daarbij wel rekening met de eis in [bovenstaande formule](int_norm)

```{exercise}
:label: ex-druktemp-7
We kunnen de gevonden druk nu wel uitdrukken in SI-eenheden met behulp van de voorfactoren die we voor de constanten hebben gevonden, maar daar komt niet de 10 bar uit van de fietsband die we wilden modelleren. Verklaar waardoor dit komt.
```

```{solution} ex-druktemp-7
De simulatie is 2D. De druk is daarom kracht per lengte van de wand (N/m), en niet kracht per oppervlak (N/m^2 = Pa) zoals in een echte, driedimensionale fietsband. Daarom zal de uitkomst niet precies 10 bar zijn.
```


```{exercise}
:label: ex-druktemp-8

De techniek die we hierboven hebben toegepast wordt *exponentieel voortschrijdend gemiddelde* genoemd.
Leg op basis van de vormen die je ziet en de bijbehorende wiskunde uit dat dit een logische naamgeving is.
```

```{solution} ex-druktemp-8
P_i = α · P(i) + (1 − α) · P_{i−1} is de formule voor het berekenen van P op plek i met middelen.
P_{i−1} wordt met dezelfde formule berekend: P_{i−1} = α * P(i-1) + (1 - α) * P_{i-2}. Als je dat invult, en dit steeds herhaalt, krijg je:
P_i = α * P(i) + α(1 - α) * P(i-1) + α(1 - α)^2 * P(i-2) + α(1 - α)^3 * P(i-3) + ...

Bij elke nieuwe meting worden alle eerdere metingen nog een keer met (1 − α) vermenigvuldigd, dus het gewicht neemt exponentieel af.
P_i is een gewogen gemiddelde van alle eerdere metingen. En bij elke tijdstap komt er een nieuwe meting bij en tellen de oude minder mee. Daar komt voortschrijdend vandaan.
```

```python
#Exercise 7 
massa_eenheid = 28 * 1.66054e-27 # N_2 [kg]
snelheid_eenheid = 417 # [m/s]
lengte_eenheid = 1e-9 # [m]

# 1 drukeenheid in de simulatie = impuls / (lengte * tijd) = m * v^2 / L^2
druk_eenheid = massa_eenheid * snelheid_eenheid**2 / lengte_eenheid**2 # [N/m]

P_simulatie = np.mean(pressures[50:]) # gemiddelde druk in simulatie-eenheden
P_SI = P_simulatie * druk_eenheid
print("Druk in SI:", P_SI, "N/m")
```

Om te voorspellen welke waarde de druk hier dan wel krijgt, moeten we de formule verder ontwikkelen. We hebben al gezien dat de druk ten gevolge van de stoot op de wand werd gegeven door:

$$
    P = \frac{\Delta p}{l\Delta t} = \frac{2mv_x}{l\Delta t}
$$

We moeten dit natuurlijk over alle deeltjes sommeren, maar ook bepalen hoe vaak een deeltje in de tijd meedoet. De $\Delta t$ in bovenstaande formule wordt dan de tijd tussen twee botsingen voor een enkel deeltje (=$2l/v_x$). Dan is de druk voor alle deeltjes samen:

$$
    \left< P \right> = \sum_{i=1}^N \frac{2m_iv_{x,i}}{l\Delta t} = \sum_{i=1}^{N} \frac{2mv_{x,i}}{l (2l/v_{x,i})} = \frac{m}{l^2} \sum_{i=1}^{N} v_{x,i}^2 = \frac{mN}{A} \left< v_x^2\right>
$$

Omdat het systeem geen voorkeur heeft voor snelheden in de $x$ of de $y$-richting kunnen we stellen dat $\left< v_x^2 \right> = \left< v_y^2 \right> $, zodat in twee dimensies geldt dat $\left< v_x^2 \right> = \frac{1}{2} \left< v^2 \right>$. Daarmee moet de waarde voor de druk dus gelijk zijn aan:

$$
    \left< P \right> = \frac{mN}{A} \frac{\left< v^2\right>}{2}
$$ (2d_pressure)


```{exercise} 
:label: ex-druktemp9a

Controleer of je uitkomst overeenkomt met de theorie en verifieer hiermee de code.
```

```python
# theorie: waarde voor P volgens formule 7
m = 1.0
A = BOX_SIZE_0**2 # oppervlak van de box
v2_gem = np.mean([np.dot(p.v, p.v) for p in particles]) # < v^2 > van alle deeltjes
P_theorie = m * N * v2_gem / (2 * A)

print("druk theorie:", P_theorie)
print("druk simulatie:", P_simulatie)
#waardes voor de theoretische waarde van P en de waarde van P die volgt uit de simulatie zit heel dicht bij elkaar, dus de code wordt hiermee geverifieerd.
```

In [de formule voor de tweedimensionale druk](2d_pressure) kan je de structuur van de ideale gaswet herkennen. 

```{exercise}
:label: ex-druktemp9b

Herleid dezelfde formule af voor het driedimensionale geval. Laat zien welke relatie er geldt tussen de constanten voor het macroscopische (thermodynamische) model en het microscopische (mechanische) model.
```


```{solution} ex-druktemp9b
Geef hier de relatie tussen de constanten...
Nu verandert de box van een vierkant naar een kubus (met ribbe l). Ten opzichte van 2D veranderen twee dingen:
-de wand is nu een oppervlak l^2 in plaats van een lengte l
-de tijd tussen twee botsingen met dezelfde wand blijft Δt = 2l / v_x.

De druk op één wand is dan:
< P > = Σ 2m * v_{x,i} / (l^2 * Δt) = (m * N / V) * < (v_x)^2 >

In 3D is er geen voorkeursrichting, dus < (v_x)^2 > = < (v_y)^2 > = < (v_z)^2 >. 

Omdat v^2 = (v_x)^2 + (v_y)^2 + (v_z)^2, geldt < (v_x)^2 > = 1/3 * < v^2 >. Dan:

< P > = m * N * < v^2 > / (3V)

Relatie tussen constanten microscopisch/macroscopisch:

- Macroscopisch (thermodynamisch): het gas als geheel
Je kijkt naar druk P, volume V, temperatuur T en hoeveelheid gas n (in mol) en niet naar losse moleculen. Het verband is de ideale gaswet:

P * V = n * R * T, waarbij R = 8,314 J/(mol*K)

- Microscopisch (mechanisch): de losse deeltjes
Je kijkt naar de N moleculen zelf, met massa m en snelheid v, die tegen de wanden botsen:

P * V = 1/3 * N * m * < v^2 >

Beide formules beschrijven hetzelfde gas, dus zijn gelijk aan elkaar:

n * R * T = 1/3 * N * m * < v^2 > 
Waarbij N = n * N_A (met N het aantal deeltjes, n is het aantal mol van het hele gas en N_A is het getal van Avogadro en is het aantal deeltjes per mol) en k = R / N_A invullen geeft:

< 1/2 * m * v^2 > = (3/2) * k * T

Dus de constante R uit het macroscopische model hoort bij een mol gas en de constante k uit het microscopische model hoort bij één deeltje. Ze zijn verbonden via R = N_A * k. En de temperatuur, die je macroscopisch meet, is microscopisch een maat voor de gemiddelde bewegingsenergie van de deeltjes.
```


```{exercise}
:label: ex-druktemp-12
Push je werk naar GitHub, en merge een van de twee branches naar main. Ga je voor excellent? Doe dan eerst onderstaande opdracht ook.
```


```{exercise} 🌶 Uitbreiding
:label: ex-druktemp-13
Je ziet dat de druk een statistisch bepaalde grootheid is die met de tijd varieert. Het is interessant om dit te onderzoeken.

- Maak een histogram van de drukwaardes die je meet gedurende een simulatie.
- Maak de lengte van de simulatie lang genoeg zodat dit histogram op het oog voldoende reproduceert.
- Bepaal de breedte van de verdeling van drukwaardes met een eigen gekozen definitie.
- Verhoog het aantal deeltjes met een factor twee en herhaal je berekening.
- Schat hieruit de statistische variatie in de druk bij een volume met $10^{23}$ deeltjes.


```python

```

```python
def simulatie(N_deeltjes, N_stappen): #draait de simulatie met N_deeltjes en geeft de (gemiddelde) druk per tijdstap terug
    global N, BOX_SIZE_0, pressure
    N = N_deeltjes
    BOX_SIZE_0 = np.sqrt(N * 2.5) # box mee laten schalen: 2.5 oppervlak per deeltje, zie eerdere opgave!
    particles = []
    create_particles(particles) #aanmaken van N aantal deeltjes
    pressure = 0.0 # gemiddelde druk bij de start op 0
    drukken = np.zeros(N_stappen) # lege array met een plek voor de druk van elke tijdstap
    for i in range(N_stappen): # herhaal voor elke tijdstap
        take_time_step(particles) # 1 tijdstap: bewegen, botsen en wanden: de handle_walls functie rekent de druk uit
        drukken[i] = pressure # druk van deze tijdstap opslaan op plek i
    return drukken[200:] # eerste 200 stappen weglaten: daar loopt de druk nog op

N_stappen = 5000 # lang genoeg voor een stabiel histogram

druk_40 = simulatie(40, N_stappen)
druk_80 = simulatie(80, N_stappen) # 2x zoveel deeltjes

# de relatieve breedte: de schommeling als deel van de druk zelf.
# np.std(druk_40) geeft hoe ver de drukwaarden gemiddeld van het gemiddelde af liggen.
breedte_40 = np.std(druk_40) / np.mean(druk_40)
breedte_80 = np.std(druk_80) / np.mean(druk_80)

# histogrammen
plt.figure()
plt.hist(druk_40, bins=40, alpha=0.6, density=True, label='N = 40')
plt.hist(druk_80, bins=40, alpha=0.6, density=True, label='N = 80')
plt.xlabel('druk [a.u.]')
plt.ylabel('kansdichtheid')
plt.legend()
plt.show()

print("N = 40: gemiddelde", np.mean(druk_40), " relatieve breedte", breedte_40)
print("N = 80: gemiddelde", np.mean(druk_80), " relatieve breedte", breedte_80)

# schatting voor 10^23 deeltjes
factor = breedte_80 / breedte_40 # zoveel smaller wordt de breedte bij 2x zoveel deeltjes
breedte_1e23 = breedte_40 * factor**71 # 71 keer verdubbelen: 40 * 2^71 is ongeveer 10^23 deeltjes
print("relatieve variatie bij 10^23 deeltjes:", breedte_1e23)

# initiële waarden terugzetten
N = 40
BOX_SIZE_0 = 10
```

```python



```

```python

```
