#  NB 4: De Maxwell-Boltzmann snelheidsverdeling

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```

## Doelen
We hebben al gezien in het vorige werkblad dat de snelheid van de deeltjes en de temperatuur aan elkaar gerelateerd zijn. In dit werkblad gaan we dat verder bekijken.

Eerst nemen we alle delen over van de code die we opnieuw moeten gebruiken:
- class voor particles
- functies voor een lijst aan deeltjes

Daarna voegen we de code toe voor het bekijken van de dynamiek van de deeltjes:
- We kijken naar de verschillende richtingen
- We bepalen de kansverdeling van de snelheden van de deeltjes

Zie voor de verdere inhoudelijke achtergrond de [Feynman lectures on Physics](https://www.feynmanlectures.caltech.edu/I_40.html).
<!-- #endregion -->

## Laden van eerdere code

Eerst nemen we de pakketten van Python en de constanten voor de simulatie over. 

```python tags=["NB4_init_1"]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.optimize import curve_fit

BOX_SIZE_0 = 10                # Hoogte en lengte startvolume
N = 40                         # Aantal deeltjes
V_0 = 1                        # Startsnelheid van deeltjes
RADIUS = 0.3                   # Straal van moleculen
DT = 0.1 * RADIUS / V_0        # Tijdstap om geen botsing te missen
```

Dan maken we weer gebruik van de klasse voor het deeltje:

```python tags=["NB4_init_2"]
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
    return np.linalg.norm(p1.r - p2.r) < (p1.R + p2.R)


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
```

En we laten de deeltjes met de wanden botsen, zodat er sprake is van een druk en een temperatuur in een gesloten volume.

```python tags=["NB4_init_3"]
def box_collision(particle: ParticleClass):
    ''' botsing met harde wanden '''
    if abs(particle.r[0]) + particle.R > BOX_SIZE_0/2: 
        particle.v[0] = -particle.v[0]                                        # Omdraaien van de snelheid
        particle.r[0] = np.sign(particle.r[0]) * (BOX_SIZE_0/2 - particle.R)  # Zet terug net binnen box                 
    if abs(particle.r[1]) + particle.R > BOX_SIZE_0/2: 
        particle.v[1] = -particle.v[1]     
        particle.r[1] = np.sign(particle.r[1]) * (BOX_SIZE_0/2 - particle.R) 
```

## Functies aan een lijst van deeltjes

Waarbij we al deze functies uitvoeren en samennemen over een lijst met deeltjes:

```python tags=["NB4_init_4"]
def create_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes  in lijst """
    particles.clear()
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
        
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])

def handle_walls(particles):
    """ botsing met wanden controleren voor alle deeltjes in lijst """
    for p in particles:
        box_collision(p)

def take_time_step(particles):
    """ zet tijdstap voor een lijst deeltjes en verwerk alle botsingen onderling en met wanden """
    for p in particles:
        p.update_position()
    handle_collisions(particles)
    handle_walls(particles)  
```

## Eerste simulatie ter controle

Zoals we inmiddels gewend zijn draaien we eerst een korte simulatie om te verifiëren of alle code correct is overgenomen:

```python tags=[]
particles = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)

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
plt.show()
```

## Equipartitiebeginsel

Dit beginsel is heel belangrijk voor de thermodynamica en stelt dat de energie in thermodynamisch evenwicht gelijk wordt verdeeld over de toegankelijke vrijheidsgraden. Laten we dit eerst verifiëren in onze simulatie.

```{exercise} 
:label: ex-boltzmann-1
Maak een alternatieve vorm van de functie `create_particles` die alle deeltjes een beginsnelheid `V_0` volledig in de verticale richting geeft. Laat de regel `particles.clear()` staan. Deze zorgt ervoor dat je de lijst eerst leegmaakt als je een nieuwe beginsituatie wilt creëren en de variabele al eerder is aangemaakt. 
```

```python tags=["NB4_uniform_particles"]
# jouw antwoord

def create_uniform_particles(particles):
    """ Leegmaken en opnieuw aanmaken van deeltjes met uniforme snelheid in lijst """
    particles.clear()
    for i in range(N):
        vx = 0 # geen snelheid in de horizontale richting
        vy = np.random.choice([-1, 1]) * V_0 # hele snelheid verticaal: willekeurig omhoog of omlaag
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2) # willekeurige plek in de box
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
```


```{exercise}
:label: ex-boltzmann-2
Creëer `N` deeltjes met deze functie en plot hiervan de kinetische energie in de $x-$ en de $y-$richting als functie van tijd. Neem zoveel tijdstappen als dat er in principe nodig zijn om de deeltjes twee keer de lengte van het volume af te laten leggen. 
```

```python tags=["NB4_numsteps"]
# Jouw antwoord

def calculate_num_steps():
    """ aantal tijdstappen om 2x de lengte van de box af te leggen """
    afstand = 2 * BOX_SIZE_0 # twee keer de lengte van het volume
    stap = V_0 * DT # afstand per tijdstap
    return int(afstand / stap) # int: aantal stappen moet een geheel getal zijn

N_steps = calculate_num_steps()

particles = []
create_uniform_particles(particles) # alle deeltjes beginnen verticaal

E_x = np.zeros(N_steps) # kinetische energie in x-richting per tijdstap
E_y = np.zeros(N_steps) # kinetische energie in y-richting per tijdstap

for i in range(N_steps):
    take_time_step(particles)
    E_x[i] = sum(0.5 * p.m * p.v[0]**2 for p in particles) # 1/2 * m * vx^2, opgeteld over alle deeltjes
    E_y[i] = sum(0.5 * p.m * p.v[1]**2 for p in particles) # 1/2 * m * vy^2, opgeteld over alle deeltjes

tijd = np.arange(N_steps) * DT

plt.figure()
plt.plot(tijd, E_x, label='$E_{kin,x}$')
plt.plot(tijd, E_y, label='$E_{kin,y}$')
plt.plot(tijd, E_x + E_y, 'k--', label='$E_{kin}$ totaal')
plt.xlabel('tijd')
plt.ylabel('kinetische energie')
plt.legend()
plt.show()

# In de grafiek is te zien dat na ongeveer 2.5 s dat de energie eerlijk verdeeld is: rond 10 in beide richtingen. 
# Dat is het equipartitiebeginsel: elke richting krijgt gemiddeld evenveel energie.
```

<!-- #region tags=[] -->
Aan het resultaat van je simulatie kan je zien dat de deeltjes zich inderdaad gedragen volgens equipartitiebeginsel. Afwijkingen van het gemiddelde zijn het gevolg van de statistiek en worden voor grotere aantallen deeltjes relatief kleiner. 
<!-- #endregion -->

<!-- #region tags=[] -->
## De snelheidsverdeling

In het vorige werkblad hebben we al gezien dat er een relatie is tussen de snelheid van de deeltjes en de temperatuur. Je kan hierdoor al vermoeden dat de snelheid van de deeltjes wordt gegeven door een verdeling die van de temperatuur afhangt. De vraag is dus of we deze functie kunnen vinden.  

Om de snelheidsverdeling van de deeltjes te bepalen kan je gebruik maken van de functie histogram van python. Laten we daarom een simulatie draaien waarin we vanuit een willekeurige beginsituatie 100 tijdstappen zetten en daarna de snelheidsverdeling plotten:
<!-- #endregion -->

```python
particles = []

create_uniform_particles(particles)
for i in range(calculate_num_steps()):
    take_time_step(particles)

speeds = [np.linalg.norm(p.v) for p in particles] #np.linalg.norm(p.v) rekent de lengte van die vector uit met Pythagoras van de snelheidsvector.


plt.figure()
plt.xlabel('Speed')
plt.ylabel('Count')

plt.hist(speeds, bins=10, fill='True', density=True)

plt.show()

```

### Voldoende statistiek

Als je de simulatie hierboven een aantal keer uitvoert, dan zal je zien dat de statistiek onvoldoende is om een reproduceerbaar antwoord te krijgen. We kunnen het aantal deeltjes toe laten nemen om meer statistiek te krijgen, maar dat kost heel veel rekenkracht. Het is een goedkopere oplossing om de statistiek te bepalen op verschillende momenten in de tijd en deze statistische resultaten te middelen. De onderstaand code laat de deeltjes 5000 tijdstappen zetten en noteert de snelheid van alle deeltjes op elke 250e tijdstap. Het histogram wordt dan bepaald door de snelheden bij elke $250^e$ tijdstap samen te nemen. 

Door de simulatie een aantal keer te draaien zie je dat de verdeling al een stuk stabieler wordt. 

```python tags=["NB4_init"]
particles = []
num_bins = 10
tot_counts = np.zeros(num_bins, dtype=float)

plt.figure()
plt.xlabel('Speed')
plt.ylabel('Count')

create_uniform_particles(particles)

for i in range(5000):
    take_time_step(particles)
    if i % 250 == 0:
        speeds = [np.linalg.norm(p.v) for p in particles]
        partial_counts, bins = np.histogram(speeds, bins=num_bins, density='True', range=[0,3*V_0])
        #Maakt een histogram van die snelheden, maar tekent het niet. Het geeft twee dingen terug:
        #partial_counts: hoe hoog elk staafje is (10 getallen, want num_bins = 10)
        #bins: de grenzen van de staafjes.
        #range=[0, 3*V_0] zorgt dat de staafjes elke keer dezelfde grenzen hebben (van 0 tot 3). Dat is nodig, anders kun je de histogrammen niet bij elkaar optellen.
        tot_counts += partial_counts #Telt de hoogtes van dit histogram op bij het totaal.

norm_counts = tot_counts / 20
plt.stairs(norm_counts, bins, fill='True')
plt.show()
```

```{note} stairs vs histogram
In de vorige opdracht gebruikten we `plt.hist()` waar we nu `plt.stairs()` gebruiken. Het verschil is dat plt.stairs een voorgerekende histogram waarden als input neemt en deze weergeeft, terwijl plt.hist de histogramwaarden zelf berekent en vervolgens weergeeft.
```



### De mathematische vorm van de snelheidsverdeling

De meest algemene vorm van de snelheidsverdeling heeft de vorm $f_{2D}(\vec{v})$. Dat wil zeggen dat er bij elke unieke combinatie van $x$ en $y$-component van de snelheid een specifieke kans hoort. We weten echter al dat dit niet het geval kan zijn. De natuur heeft helemaal geen voorkeur voor richting en wij kunnen zelf kiezen hoe ons assenstelsel georiënteerd is. De kans is dus alleen afhankelijk van de modulus van de snelheid en onafhankelijk van de richting. We kunnen de verdeling daarom weergeven als $f_{2D}(v)$ (zonder pijl voor de vector). 

We kunnen de verdeling nog scherper definiëren door te stellen dat de componenten van de snelheid onderling onafhankelijk zijn. De functie $f_{2D}$ is daarom te splitsen in aparte functies voor de $x$ en $y$-richting. Combineren we dit met onze conclusie van de vorige paragraaf dan moet dus gelden dat we de functie kunnen splitsen in twee functies voor $x$ en $y$ die onderling precies hetzelfde zijn en ook hetzelfde als $f(v)$:

$$
    f_{2D}(v)=f(v_x)f(v_y)
$$


Laten we nu de snelheidsverdeling beschouwen langs een willekeurige richting $r$, die een lineaire combinatie van de $x$- en $y$-richting is. Omdat dit een deelverzameling is van de twee-dimensionale snelheidsverdeling moet bovenstaande relatie hiervoor nog steeds gelden. Om de vorm van deze functie te vinden stellen we nu een differentiaalvergelijking op door te differentiëren naar $v_x$:

$$
    \frac{d}{dv_x}f(v_r)=\frac{d}{dv_x}f(v_x)f(v_y)
$$

Om de linkerkant uit te werken, passen we de kettingregel toe:

$$
    \left(\frac{\partial f(v)}{\partial v_r}\right)\left(\frac{\partial v_r}{\partial v_x}\right)=f(v_y)\frac{df(v_x)}{dv_x}
$$

Met de Stelling van Pythagoras wordt dit:

$$
    \frac{v_x}{v_r}\left(\frac{\partial f(v_r)}{\partial v_r}\right)=f(v_y) \frac{df(v_x)}{dv_x}
$$


Om deze differentiaalvergelijking op te lossen willen we een scheiding van variabelen toepassen. Daarvoor willen we eerst af van de variabele $v_y$. Dat kan door de vergelijking te delen door $f(v_r)=f(v_x)f(v_y)$ en de $v_x$ naar de andere kant te brengen:

$$
    \frac{1}{v_r f(v_r)}\left(\frac{\partial f(v_r)}{\partial v_r}\right)=\frac{1}{v_x f(v_x)} \frac{df(v_x)}{dv_x}
$$


Je kan precies dezelfde redenering ook opzetten vanuit de $y$-coördinaat in plaats van de $x$-coördinaat. De termen die je hier gevonden hebt zijn daarmee functies van verschillende en onderling onafhankelijke variabelen die toch hetzelfde antwoord geven. Ze moeten daarom constant zijn. Die constante noemen we $-2\alpha$ omdat dit de formules verderop vereenvoudigt:

$$
    \frac{1}{v_r f(v_r)}\left(\frac{\partial f(v_r)}{\partial v_r}\right)=\frac{1}{v_x f(v_x)} \frac{df(v_x)}{dv_x}=\frac{1}{v_y f(v_y)} \frac{df(v_y)}{dv_y} = -2\alpha
$$


Misschien herken je hier al de vorm die $f(v_x)$ moet hebben om hieraan te voldoen, maar om dit makkelijker te maken, kunnen we de vergelijking een beetje herschrijven:

$$
    \frac{df(v_x)}{f(v_x)}=-2\alpha v_x dv_x
$$


We kunnen beide zijden nu rustig integreren, zodat de oplossing wordt gegeven door:

$$
    f(v_x)=A \exp\left(-\alpha v_x^2\right)
$$


Bij het vak Multivariabele Analyse zal je deze integraal ook tegenkomen. Daar wordt bewezen dat de integraal onder deze functie precies "1" is als (we zeggen ook wel: de functie is _genormaliseerd_):

$$
    A = \sqrt{\frac{\alpha}{\pi}}
$$


Om ook de waarde van $\alpha$ te bepalen, kunnen we nu eisen dat deze formule de juiste waarde moet geven voor het gemiddelde van het kwadraat van de snelheid in de $x$-richting:

$$
    \left< v_x^2 \right> = \frac{kT}{m} = \sqrt{\frac{\alpha}{\pi}} \int_{-\infty}^{\infty} v_x^2 \exp\left(-\alpha v_x^2\right)dv_x
$$


Partieel integreren levert op:

$$
    \alpha = \frac{m}{2kT},
$$

zodat de snelheidsverdeling voor twee dimensies uiteindelijk de vorm heeft:

$$
    f_{2D}(v_x,v_y)=f(v_x)f(v_y)=\frac{m}{2\pi kT} \exp\left( -\frac{m(v_x^2+v_y^2)}{2kT} \right)
$$


Om hieruit de snelheidsverdeling $f_{2D}(v)$ te bepalen, moeten we nog een extra stap nemen. Het aantal combinaties van $v_x$ en $v_y$ dat overeenkomt met de snelheid $v$ is namelijk afhankelijk van $v$. Dit wordt gegeven door de cirkelomtrek met middelpunt $(v_x=0,v_y=0)$ en straal $v$. Zodoende is de snelheidsverdeling voor de modus van de snelheid gegeven door:

$$
    f_{2D}(v)=\frac{mv}{kT} \exp\left( -\frac{mv^2}{2kT} \right)
$$


```{exercise}
:label: ex-boltzmann-3
Maak een fit van het histogram dat je hierboven hebt gemaakt en haal hieruit de temperatuur. LET OP: De variabele `bins` die hierboven is gebruikt, geeft de grenzen weer van de bins. Het aantal elementen in de array `norm_counts` bevat dus een element minder dan het array `bins`. Voor het fitten moet je gebruik maken van de centrale snelheidswaardes van de bins.  
```

```python tags=["NB4_maxwell2d"]
# Jouw antwoord

particles = []
num_bins = 20
tot_counts = np.zeros(num_bins, dtype=float)

plt.figure()
plt.xlabel('Speed')
plt.ylabel('Count')

create_uniform_particles(particles)

for i in range(5000):
    take_time_step(particles)
    if i % 250 == 0:
        speeds = [np.linalg.norm(p.v) for p in particles]
        partial_counts, bins = np.histogram(speeds, bins=num_bins, density='True', range=[0,3*V_0])
        tot_counts += partial_counts

norm_counts = tot_counts / 20

from scipy.optimize import curve_fit

def maxwell2d(v, a): #2D Maxwell-snelheidsverdeling (formule 13) met a = m / (kT)
    return a * v * np.exp(-a * v**2 / 2)

# middens van de bins: gemiddelde van linker- en rechtergrens van elke bin
bin_centers = (bins[:-1] + bins[1:]) / 2

# fit van de verdeling aan het histogram
val, cov = curve_fit(maxwell2d, bin_centers, norm_counts, p0=[1])
a_fit = val[0]
a_err = np.sqrt(np.diag(cov)) # onzekerheid in a

# temperatuur in simulatie-eenheden: kT = m / a
m = 1.0
kT_sim = m / a_fit

# temperatuur in kelvin, met de omrekenfactoren uit het eerste werkblad
k = 1.380649e-23 # [J/K]
massa_eenheid = 28 * 1.66054e-27 # 1 massa-eenheid = massa N_2 [kg]
snelheid_eenheid = 417 # 1 snelheidseenheid [m/s]
T_kelvin = kT_sim * massa_eenheid * snelheid_eenheid**2 / k #want kT is energie, en de energie-eenheid wordt gegeven door massa_eenheid * snelheid_eenheid**2

print("a =", a_fit, "±", a_err)
print("kT =", kT_sim, "(simulatie-eenheden)")
print("T =", T_kelvin, "K")

# histogram en fit samen plotten
v_plot = np.linspace(0, 3*V_0, 200)
plt.stairs(norm_counts, bins, fill=True, alpha=0.5, label='simulatie')
plt.plot(v_plot, maxwell2d(v_plot, a_fit), 'r', label=f'fit: a = {a_fit:.2f}')
plt.legend()
plt.show()
```

```python
#Exercise 4:

#Alle deeltjes beginnen met snelheid V_0 = 1 en massa m = 1. In 2D geldt kT = < 1/2 * m * v^2 >, dus:
#kT_verwacht = 1/2 * m * (V_0)^2 = 1/2 * 1 * 1^2 = 0,5 -> a_verwacht = m / kT = 2
#In kelvin is dat 0,5 * 28 * 1.66054 * 10^(-27) * 417^2 / 1,38 * 10^(-23) = 293 K (kamertemperatuur).
#Uit de fit vinden we a = 2.002354733111359 ± 0.11825015 en dat komt binnen de onzekerheid overeen met de verwachten a.
#En de temperatuur die volgt uit de simulatie is T = 292.4523944576778 K.
#De simulatie geeft dus de temperatuur die hoort bij de gekozen constanten.
```

```{exercise}
:label: ex-boltzmann-4
Controleer of de temperatuur van de verdeling klopt met je verwachting en overeenkomt met de constanten die je bovenaan hebt gekozen. Daarna kun je de opdracht pushen naar GitHub en een merge doen. Ga je voor excellent? Doe dan eerst onderstaande opdracht.
```


```{exercise} 🌶 Uitbreiding
:label: ex-boltzmann-5
We kunnen deze opdracht makkelijk uitbreiden door de deeltjes van verschillende massa's in de simulatie te stoppen:

- Pas de massa van de helft van de deeltjes aan zodat hun massa 4 keer zo groot is als die van de andere helft.
- Splits het snelheidshistogram in twee kleuren: voor elke massa een aparte kleur.
- Vind de juiste grootheid, zodat de twee histogrammen voor de verschillende massa's er hetzelfde uitzien en over elkaar vallen.
- Bedenk zelf een interessante uitbreiding.
```

```python tags=["NB4_excellent"]
m_licht = 1.0
m_zwaar = 4.0 #4x zo zwaar

def create_two_mass_particles(particles): #helft van de deeltjes m = 1, andere helft m = 4, allemaal verticaal met snelheid V_0
    particles.clear() #Maakt de lijst eerst leeg, zodat er geen oude deeltjes blijven staan.
    for i in range(N): #Herhaalt N = 40 keer, één keer per deeltje.
        if i < N / 2: #Voor de deeltjes 0 tot en met 19 is de massa m_licht
            m = m_licht
        else: #Voor de deeltjes 20 tot en met 39, is de massa m_zwaar
            m = m_zwaar
        vy = np.random.choice([-1, 1]) * V_0 #De snelheid in de y-richting: willekeurig omhoog (+V_0) of omlaag (−V_0). Net als bij create_uniform_particles.
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2) #Een willekeurige positie in de box
        particles.append(ParticleClass(m=m, v=[0, vy], r=pos, R=RADIUS)) #Maakt het deeltje en voegt hem toe aan de array

particles = []
create_two_mass_particles(particles)

snelheid_licht, snelheid_zwaar = [], [] #snelheden per soort
energie_licht, energie_zwaar = [], [] #kinetische energieën per soort
E_gem_licht, E_gem_zwaar = [], [] #gemiddelde energie per soort, elke tijdstap (voor de uitbreiding)

for i in range(5000):
    take_time_step(particles)

    # uitbreiding: gemiddelde kinetische energie per soort bijhouden
    E_gem_licht.append(np.mean([p.kin_energy for p in particles if p.m == m_licht])) #np.mean() neemt het gemiddelde van die 20 energieën
    E_gem_zwaar.append(np.mean([p.kin_energy for p in particles if p.m == m_zwaar]))

    if i % 250 == 0 and i > 0: # elke 250 stappen een "foto" (beginsituatie overslaan, want alle deeltjes hebben dan nog precies snelheid van 1)
        for p in particles:
            if p.m == m_licht:
                snelheid_licht.append(np.linalg.norm(p.v)) #de lengte van de snelheidsvector
                energie_licht.append(p.kin_energy)
            else:
                snelheid_zwaar.append(np.linalg.norm(p.v))
                energie_zwaar.append(p.kin_energy)

#snelheidshistogram in twee kleuren
plt.figure()
plt.hist(snelheid_licht, bins=20, range=[0, 3*V_0], density=True, alpha=0.5, color='blue', label='m = 1')
plt.hist(snelheid_zwaar, bins=20, range=[0, 3*V_0], density=True, alpha=0.5, color='red', label='m = 4')
plt.xlabel('snelheid')
plt.ylabel('kansdichtheid')
plt.legend()
plt.show()

#histogram van de kinetische energie: valt voor beide massa's over elkaar
plt.figure()
plt.hist(energie_licht, bins=20, range=[0, 6], density=True, alpha=0.5, color='blue', label='m = 1')
plt.hist(energie_zwaar, bins=20, range=[0, 6], density=True, alpha=0.5, color='red', label='m = 4')
plt.xlabel('kinetische energie')
plt.ylabel('kansdichtheid')
plt.legend()
plt.show()

#uitbreiding: gemiddelde energie per soort in de tijd
tijd = np.arange(len(E_gem_licht)) * DT
plt.figure()
plt.plot(tijd, E_gem_licht, 'b', label='m = 1')
plt.plot(tijd, E_gem_zwaar, 'r', label='m = 4')
plt.xlabel('tijd')
plt.ylabel('gemiddelde kinetische energie per deeltje')
plt.legend()
plt.show()

print("gemiddelde snelheid: licht", np.mean(snelheid_licht), " ,zwaar", np.mean(snelheid_zwaar))
print("gemiddelde energie:  licht", np.mean(energie_licht), " ,zwaar", np.mean(energie_zwaar))
```

```python

```
