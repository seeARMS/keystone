// Offline SVG plates for the docs changelog. No clock, fonts, network or image library.
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path => fileURLToPath(new URL(path, import.meta.url));
const topics = JSON.parse(readFileSync(here('../src/lib/release-art.json'), 'utf8'));
const output = here('../public/docs/images/releases/');
const repeat = (n, fn) => Array.from({length: n}, (_, i) => fn(i)).join('');
const group = (x, y, k, body) => `<g transform="translate(${x} ${y}) scale(${k})">${body}</g>`;
const path = (d, fill, more='') => `<path d="${d}" fill="${fill}" ${more}/>`;
const line = (d, stroke, w=1, more='') => `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${w}" ${more}/>`;
const rect = (x,y,w,h,fill,r=0) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" rx="${r}"/>`;
const dot = (x,y,r,fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
const oval = (x,y,rx,ry,fill) => `<ellipse cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" fill="${fill}"/>`;

const [sky, mist, far, hill, dim, mid, ink, white, blue, signal, ice, night, tint] =
  'sky mist far hill dim mid ink white blue signal ice night tint'.split(' ').map(name => `var(--${name})`);
const hatch = 'url(#h)', dots = 'url(#d)';
const palette = `<style>
svg{--sky:#e9f3ff;--mist:#fafdff;--far:#d3e6fb;--hill:#abc8ea;--dim:#7797bd;--mid:#496789;--ink:#152d4b;--white:#fff;--blue:#006bff;--signal:#0059ed;--ice:#a2d6ff;--night:#081b35;--tint:#f8fbff}
@media(prefers-color-scheme:dark){svg{--sky:#0c203a;--mist:#19304c;--far:#1a3659;--hill:#26486e;--dim:#43638a;--mid:#698db6;--ink:#a3c2e5;--white:#d9edff;--blue:#187aff;--signal:#66beff;--ice:#8dccff;--night:#051427;--tint:#2e4a6c}}
</style>
<defs>
<pattern id="h" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M-1 1l2-2M0 5l5-5M4 6l2-2" stroke="#082856" stroke-width=".9" opacity=".38"/></pattern>
<pattern id="d" width="4" height="4" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r=".9" fill="#0a366b" opacity=".3"/></pattern>
</defs>`;
const cloud = (x,y,s) => group(x,y,s, path('M0 0Q3-6 16-6Q24-21 41-14Q54-39 82-32Q98-29 105-11Q120-17 128-6L152 0Z',mist) + line('M-12 6h61m10 0h9m50-11h42',mist,2));
const birds = (x,y,s) => group(x,y,s,line('M0 0q6 0 9 5q4-6 12-7M29-10q5 0 7 4q2-4 8-6M38 7q4-1 7 3q3-5 9-5',mid,1.7));
const tree = (x,y,s,tone=hill) => group(x,y,s,
  path('M0-18Q-37-18-38-45Q-41-65-29-80Q-27-116-3-117Q25-119 29-79Q47-53 32-31Q23-17 0-18',tone)+
  path('M-21-24Q15-30 16-65L23-59Q31-67 25-94Q36-74 36-59Q44-28 10-19Q-4-15-21-24',dots)+
  line('M0 0V-91M0-33l-23-25M-11-45v-14M0-45l20-20M0-66l-13-15M0-75l12-18',mid,2.4)+
  line('M-23-84l4 5m-9 8l2 3m40 18l3-5m-3 24l6-7',mist,2));
const hedge = (x,y,s,c) => group(x,y,s,path('M0 0Q1-22 20-20Q25-46 47-41Q63-42 68-25Q85-33 96-16Q121-18 125 0Z',c)+path('M2 0Q12-8 29-9Q44-28 61-17Q86-20 89-9Q110-9 120 0Z',dots));
const track = (x,y,w,h) => group(x,y,1,
  line(`M0 17V0H22 M${w-22} 0H${w}v17 M${w} ${h-17}v17h-22 M22 ${h}H0v-17`,signal,4));
function house(x,y,s) {
  return group(x,y,s,
    rect(8,-65,182,65,mist)+rect(8,-65,36,65,hill)+
    path('M0-60L58-103H147L200-60Z',dim)+path('M0-60L58-103H147L200-60Z',hatch)+
    path('M38-60L116-119L195-60Z',tint)+
    line('M32-57L116-121L201-57',mid,5)+line('M50-61L116-111L182-61',hill,2)+
    rect(105,-85,22,21,dim)+line('M116-85v21m-11-11h22',tint,3)+
    rect(59,-53,114,53,hill)+rect(62,-50,108,50,far)+
    repeat(4,i=>line(`M62 ${-41+i*12}h108`,hill,1.6))+
    repeat(6,i=>rect(66+i*17,-47,13,4,dim,1))+rect(16,-49,21,30,mid)+line('M16-35h21m-10-14v30',hill,2));
}
function wheel(x,y,r) {
  return group(x,y,r/18,dot(0,0,18,night)+dot(0,0,12,'#526b89')+dot(0,0,9,'#cfe4f6')+
    repeat(5,i=>`<path d="M-1.5-9L0-2L3-9" fill="#29476b" transform="rotate(${i*72})"/>`)+dot(0,0,3,'#27415d'));
}
function parked(x,y,s) {
  return group(x,y,s,
    oval(92,58,102,4,dim)+rect(44,-4,95,3,mid,1)+line('M52-4v5m79-5v5',mid,3)+
    path('M1 40L6 31L37 24L58 3Q61 0 70 0H147Q155 0 158 6L174 26L175 45L180 48V53H0Z','#e1eaf3',`stroke="#4e6682" stroke-width="2"`)+
    path('M46 24L63 6H91V24ZM95 6H124L126 24H95ZM129 6H149L162 24H131Z','#405977')+
    path('M68 6H80L63 24H51ZM103 6H112L97 24H95V16ZM131 8L139 6L132 16Z','#6886a4')+
    path('M1 41H175L178 51H0Z','#90a6bb')+
    line('M3 49H178M46 26L164 26M92 25V46M129 26V43M51 26V43M84 31h-6m44 0h-6',mid,1.7)+
    rect(6,33,12,5,'#fff',2)+rect(164,28,10,11,'#4e698a',1)+rect(45,21,10,6,night,3)+
    wheel(34,48,14)+wheel(146,48,14));
}
function passingCar(x,y,s) {
  return group(x,y,s,
    oval(119,66,132,6,'#17366055')+
    path('M0 23L31 20L73 4Q85 0 99 0H128Q143 1 154 7L188 25Q213 27 232 35Q241 39 243 50L247 57L242 61H11L0 53L4 39Z',blue)+
    path('M42 22L76 7Q94 2 124 4Q138 4 151 11L176 25L60 25Z',night)+
    path('M76 10Q84 7 98 7H109L104 22H51ZM115 7L131 8Q143 9 164 22H113Z','#416fa5')+
    path('M95 7H102L84 22H75ZM126 8L139 9L123 22H114ZM152 16L163 22H145Z','#8db5db')+
    path('M0 24L42 22L47 26L193 28L222 34L60 30Z',ice)+
    path('M2 40L33 42L76 40L139 37L175 38L96 51L231 45L245 58L6 56Z','#0052ca')+
    path('M0 49L26 52L80 54H169L214 50L235 53L243 49L248 58L243 61H11L0 53Z',night)+
    line('M67 55H165M219 56h23M15 29h-9',ice,2.4)+
    path('M211 35L234 38L240 44L225 43Z',white)+path('M1 29H26L18 35H3Z',night)+
    line('M111 29L108 51M162 27L171 37V48M103 32h-8M154 32h-8','#073c8b',1.8)+
    rect(153,21,14,7,night,3)+
    wheel(47,53,19)+wheel(196,53,19));
}
function passing() {
  return cloud(5,46,1.2)+cloud(575,50,.9)+birds(465,44,.8)+
    path('M0 64Q60 71 93 47L124 52L203 36L400 72Q489 84 578 61L624 65L778 20L900 60V148H0Z',far)+
    path('M0 79Q115 63 199 80T455 78T676 77T900 56V149H0Z',hill)+
    rect(0,103,900,42,far)+house(195,126,.91)+house(338,126,.63)+
    line('M420 99H900M420 121H900',mist,6)+
    repeat(26,i=>rect(423+i*19,92,5,41,mist,1))+
    tree(426,128,.76)+tree(723,129,.85)+tree(770,127,1.23,dim)+tree(121,130,1.15,dim)+tree(65,128,.8)+
    hedge(-14,132,1,mid)+hedge(108,130,.88,dim)+hedge(365,130,.56,dim)+hedge(670,130,.6,dim)+hedge(763,131,1.25,mid)+
    rect(0,129,900,93,far)+rect(0,129,900,11,mist)+line('M0 140H900',dim,2)+
    line('M0 162H900',mist,4,'stroke-dasharray="74 45"')+
    path('M0 211L900 204V222H0Z',hill)+path('M0 211L900 204V222H0Z',dots)+
    parked(194,81,1.07)+
    line('M225 175H423M335 150H425M300 184H386M269 154H314M380 139H444',signal,2.6)+
    line('M277 169H444M301 179H462M363 144H453M714 180H803',mist,3)+
    passingCar(441,110,1.04)+track(429,99,281,100);
}

// Continuous action through a size change. A different wing position in each frame.
const rotate = (angle, body, x=0, y=0) => `<g transform="rotate(${angle} ${x} ${y})">${body}</g>`;
const stroke = (color,w=2) => `stroke="${color}" stroke-width="${w}"`;
const ring = (x,y,r,c,w) => `<circle cx="${x}" cy="${y}" r="${r}" fill="none" ${stroke(c,w)}/>`;
const paper = '#f8fbff';
const slate = '#294973';
const spark = (x,y,k=1,c=signal) => group(x,y,k,path('M0-13Q2-2 11 0Q2 2 0 13Q-2 2-11 0Q-2-2 0-13',c));
function swallow(x,y,k,angle) {
  return group(x,y,k,rotate(angle+14,path('M-8 4Q-50-17-75-47Q-26-37 8-4Z',slate))+
    path('M-73-6L-36-2Q-19-11 4-6Q18-24 32-12L45-11L32-5Q22 12-33 6L-68 19L-49 4Z',ink)+
    path('M-27 5Q3 5 21-6L28-5Q14 11-27 5',ice)+dot(24,-12,1.7,sky)+
    rotate(angle,path('M-26 0Q-62-29-63-65Q-52-53-28-44Q-2-33 10-8L-8-4Z',blue)+
      path('M-25-3Q-46-17-57-44Q-39-22-11-16L-20-18Q-12-14 2-11Z','#0047b1')+
      line('M-41-46Q-10-33 0-19M-30-34L-18-27',ice,2)));
}
function continuity() {
  const frame = (x,y,k,angle) => group(x,y,k,
    rect(-6,-6,204,139,mid,10)+rect(0,0,192,127,sky,7)+dot(129,39,25,mist)+
    path('M0 97L35 84L77 103L110 77L144 82L192 57V120Q192 127 185 127H7Q0 127 0 120Z',hill)+
    path('M0 113L38 96L59 101L95 94L139 110L192 92V119Q192 127 185 127H7Q0 127 0 119Z',dim)+
    path('M0 113L38 96L59 101L95 94L139 110L192 92V119Q192 127 185 127H7Q0 127 0 119Z',hatch)+
    swallow(104,74,1,angle));
  return cloud(0,60,1.45)+cloud(736,58,1.25)+birds(718,39,.75)+
    path('M0 167Q121 111 231 139L471 102L727 99L900 124V222H0Z',far)+
    line('M-10 134H222Q420 148 635 105T910 90',dim,66)+
    line('M-10 134H222Q420 148 635 105T910 90',sky,41)+
    line('M-10 110H222Q420 124 635 81T910 66M-10 158H222Q420 172 635 129T910 114',sky,5,'stroke-dasharray="5 11"')+
    frame(152,86,.68,-34)+frame(315,57,.89,15)+frame(520,29,1.14,65)+
    line('M87 186H253Q390 186 496 190H796',signal,3)+
    dot(218,186,6,signal)+dot(401,189,6,signal)+dot(629,190,6,signal)+path('M795 182L810 190L795 198Z',signal);
}

// Keystone's three stones, from docs/public/docs/icon.svg, on the machines running it.
const mark = (x,y,k,c=paper,key=blue) => group(x,y,k,
  path('M4 18.6V15.2A8 8 0 0 1 8.37 8.07L10.18 11.64A4 4 0 0 0 8 15.2V18.6ZM15.63 8.07A8 8 0 0 1 20 15.2V18.6H16V15.2A4 4 0 0 0 13.82 11.64Z',c)+
  path('M9.53 7.59A8 8 0 0 1 14.47 7.59L13.24 11.4A4 4 0 0 0 10.76 11.4Z',key));
function traces() {
  const lanes = repeat(5,i=>group(0,36+19*i,1,
    line(`M0 0H${88+i*28}l32 32H330`,hill,2)+dot(88+i*28,0,4,dim)+dot(88+i*28,0,1.8,sky)));
  return '<g opacity=".22">'+rect(0,0,900,222,dots)+'</g>'+
    lanes+rotate(180,lanes,450,111);
}
function memory() {
  const module = group(246,73,1,
    rect(0,5,409,96,night,6)+rect(0,0,409,94,slate,6)+
    line('M0 4H403V85',dim,2)+rect(7,84,395,12,ice)+
    repeat(48,i=>rect(9+8.2*i,86,5,10,mid))+rect(193,80,12,25,sky,3)+
    repeat(8,i=>group(16+i*48,16,1,rect(0,4,40,55,night,3)+rect(0,0,40,54,'#426086',3)+rect(2,2,36,50,night,2)+line('M7 8h19m-19 5h10',slate,2)+dot(9,45,2,ice)))+
    dot(7,45,4,sky)+dot(402,45,4,sky));
  return traces()+oval(452,194,243,10,far)+
    rotate(-6,`<g opacity=".82"><rect x="237" y="39" width="408" height="94" rx="6" fill="${sky}" stroke="${dim}" stroke-width="3" stroke-dasharray="7 7"/>`+
    repeat(8,i=>line(`M${253+48*i} 95v-40h38v40`,dim,2,'stroke-dasharray="5 6"'))+'</g>'+
    module+rect(401,60,95,101,night,7)+rect(402,54,95,101,blue,7)+rect(409,60,80,89,'#0054ca',5)+
    mark(394,47,4.6,paper,ice)+line('M417 139h65',ice,3),450,111)+
    spark(691,64,1.5)+spark(724,48,.65)+spark(209,154,.7);
}
function bell(x,y,k) {
  return group(x,y,k,rotate(14,
    dot(0,31,9,night)+dot(0,-31,7,blue)+
    path('M-22-6Q-22-29 0-29Q22-29 22-6Q22 9 31 18Q35 26 25 26H-25Q-35 26-31 18Q-22 9-22-6Z',blue)+
    path('M8-26Q24-17 22-5Q22 9 31 18H-29Q11 15 8-26Z','#004dc7')+
    line('M-13-6Q-12-15-5-18',paper,4))+
    line('M-31-12Q-31-26-18-35M-42-13Q-42-33-24-45M36 1Q40-13 33-24M46 4Q52-18 41-31',signal,4));
}
function visitor() {
  return repeat(8,i=>line(`M0 ${10+i*27}H900`,far,2))+
    path('M240 222V164A148 148 0 0 1 536 164V222Z',hill)+
    path('M248 222V164A140 140 0 0 1 528 164V222Z',mist)+
    path('M258 222V164A130 130 0 0 1 518 164V222Z',far)+
    cloud(283,99,.76)+tree(286,213,.86)+tree(478,225,1.1,dim)+
    path('M289 222Q294 175 355 161L415 157Q487 168 502 222Z',blue)+
    path('M289 222Q294 175 353 161Q315 172 327 222Z','#0052c5')+
    path('M368 134H413V164Q413 189 389 189Q368 187 368 165Z','#afcbea')+
    path('M368 139H413V159Q392 172 368 154Z','#648bb9')+
    path('M346 119Q329 98 338 71Q323 53 350 53Q375 33 411 54Q432 52 434 78Q445 88 433 118Z',night)+
    dot(348,111,12,'#bcd4ee')+dot(432,111,12,'#bcd4ee')+
    path('M351 86Q379 92 405 71Q413 87 429 92V121Q426 159 393 159Q358 159 351 120Z','#dcecfb')+
    line('M363 98q6-4 13-1M402 97q6-3 13 1M390 108l-4 13h6M379 132q11 10 23-1',night,3)+
    dot(371,109,3.5,night)+dot(408,109,3.5,night)+
    line('M342 180L362 220M435 177L419 220',ice,4)+
    path('M460 222L521 149L551 166L526 222Z','#004ec4')+
    rotate(-15, path('M517 156L503 135Q498 125 506 124L518 135V101Q521 94 526 102L527 121V91Q531 84 535 92V120L538 93Q542 89 546 96L544 122L549 106Q554 100 557 108L554 138L546 156Z','#c2defb',stroke(slate,2)),530,156)+
    track(312,35,150,133)+bell(642,98,1.55)+
    hedge(70,229,1.6,dim)+hedge(636,240,1.95,dim)+hedge(798,220,1.16,hill);
}

// Draw the search terms as outlines so even an offline renderer has identical lettering.
const letters = {
  c: 'M11 7C-2 0-2 25 11 18', h: 'M1 0V19M1 11Q3 4 9 6Q12 7 12 11V19',
  i: 'M3 6V19M3 0v.2', e: 'M1 12H12Q13 5 6 5C-2 5-2 25 12 17',
  n: 'M1 6V19M1 11Q3 4 9 6Q12 7 12 11V19', o: 'M12 12A5.7 7 0 1 1 .6 12A5.7 7 0 1 1 12 12',
  d: 'M12 0V19M12 12A5.7 7 0 1 1 .6 12A5.7 7 0 1 1 12 12',
  H: 'M1 0V19M1 9H14M14 0V19', u: 'M1 6V14Q1 20 7 19Q12 19 12 13M12 6V19',
};
function query(x,y,word) {
  let dx=0;
  const outline = [...word].map(ch=>{
    const glyph=group(dx,0,1,line(letters[ch],paper,2.7));
    dx+=ch==='i'?9:ch==='H'?19:16;
    return glyph;
  }).join('');
  return group(x,y,1,rect(2,4,dx+64,46,hill,23)+rect(0,0,dx+64,46,'#0055cf',23)+ring(23,21,8,paper,2.7)+
    line('M29 27l7 7',paper,2.8)+group(46,13,1,outline));
}
function languages() {
  return cloud(39,60,1.12)+cloud(670,71,1.39)+birds(571,36,.81)+
    path('M0 112Q174 34 360 126T747 93L900 64V222H0Z',far)+
    tree(92,200,1.25)+tree(776,188,1.08,dim)+hedge(138,193,1.2,hill)+hedge(664,197,1.4,hill)+
    path('M353 197Q364 127 437 128Q495 128 516 203Z',white)+
    path('M377 121Q346 88 361 64Q389 36 425 45Q465 35 494 65L489 117Q477 164 420 159Q393 154 377 121',white,stroke(dim,2))+
    path('M424 46Q459 32 494 65L486 115Q456 124 446 109Q431 87 424 46Z',dim)+
    path('M396 46Q376 34 353 56Q320 100 342 133Q365 146 375 112Z',slate)+
    path('M466 50Q489 35 510 57Q546 109 525 130Q504 146 493 107Z',slate)+
    line('M351 121Q343 98 360 79M518 119Q526 103 509 78',dim,3)+
    dot(402,95,6,night)+dot(462,95,6,night)+dot(404,93,1.6,paper)+dot(464,93,1.6,paper)+
    path('M416 111Q432 103 448 111Q446 124 432 128Q418 123 416 111Z',night)+
    path('M418 138Q424 170 438 161Q444 157 447 138L432 132Z',blue)+
    line('M432 125V132Q419 145 407 131M432 132Q444 145 456 131',night,3.7)+
    rect(0,182,900,40,dim)+repeat(19,i=>group(i*51-25,177,1,path('M0 45V0L23-9L47 0V45Z',hill)+dot(23,16,2.7,mid)+rect(37,0,9,45,dots)))+
    [348,474].map(x=>group(x,165,1,rect(0,0,53,31,paper,15)+line('M15 29v-11M32 29v-11',dim,2.5))).join('')+
    query(180,40,'hond')+query(568,55,'Hund')+query(588,116,'chien');
}

function camera(x,y,k) {
  return group(x,y,k,rect(0,-26,18,117,mid,7)+path('M10 34H36L68-3L89 15L49 56H10Z',dim)+dot(45,43,15,slate)+dot(45,43,7,ice)+
    rotate(13,rect(42,-53,125,88,white,33)+path('M45-1Q66 19 166 6V35H81Q48 35 45-1',hill)+
    oval(160,-9,35,45,dim)+oval(164,-9,31,41,night)+oval(166,-9,24,32,slate)+oval(169,-9,18,25,night)+
    oval(171,-9,10,15,blue)+oval(175,-16,5,7,paper)+dot(159,23,3,ice)+
    line('M68-37H128',paper,4)+mark(64,-31,1.7,slate),100,5));
}
function stream() {
  const paths='M365 111H643M474 111C536 111 508 44 574 44H639M474 111C536 111 508 178 574 178H639';
  return rect(0,0,900,222,dots)+path('M0 0H204Q270 98 412 0H900V222H736Q639 195 519 222H0Z',sky)+
    line('M112-3V230M150-3V230M0 50H146M0 155H146',far,4)+
    line(paths,hill,13)+line(paths,signal,5)+line('M365 111H445',ice,2,'stroke-dasharray="5 8"')+
    dot(475,111,12,signal)+dot(475,111,5,sky)+
    camera(157,98,1.14)+
    group(626,16,1,rect(0,0,78,56,blue,12)+path('M32 12V44L56 28Z',paper))+
    group(632,89,1,track(0,0,66,44)+dot(33,22,12,signal))+
    group(626,154,1,rect(0,0,78,44,'#0058dd',10)+path('M15 41L15 55L36 41Z','#0058dd')+
    line('M17 16H61M17 28H48',paper,4))+
    spark(400,57,.8)+spark(238,190,1)+spark(753,133,1.1);
}

function priority() {
  const message=group(0,0,1,
    rect(0,3,144,65,hill,10)+rect(0,0,144,65,tint,10)+path('M18 64V78L42 64',tint)+line('M20 20h104M20 32h97M20 44h64',mid,4));
  return cloud(55,102,1.2)+cloud(729,60,.94)+
    path('M0 150L42 131L102 148L172 116L241 163L337 184L481 138L530 149L661 111L710 137L773 98L900 162V222H0Z',far)+
    path('M0 164L81 195L165 161L290 202L463 164L535 187L600 152L715 170L835 116L900 130V222H0Z',hill)+
    path('M0 164L81 195L165 161L290 202L463 164L535 187L600 152L715 170L835 116L900 130V222H0Z',dots)+
    group(234,97,.87,message)+group(207,116,.89,message)+group(179,139,.87,message)+
    line('M316 77Q379 75 417 64M355 108L470 82M345 124L465 101M372 143L426 132',signal,3)+
    line('M377 120L499 95M276 76H305M442 63L469 55',white,3)+
    path('M408 78L704 21L572 167L512 124L470 151L473 104Z',blue)+
    path('M473 104L704 21L499 116L470 151Z','#00368d')+
    path('M499 116L512 124L470 151Z',night)+path('M408 78L704 21L473 104Z','#439bff')+
    line('M424 80L677 28M474 104L677 30M499 116L677 30',ice,2)+
    line('M536 114L594 88M551 124L580 111',paper,4)+spark(720,106,1.2)+spark(754,120,.6);
}
function walker(x,y,k) {
  return group(x,y,k,
    line('M-16-72L-24-38L-49-9',slate,17)+line('M-3-70L17-45L30-7',night,17)+
    path('M-54-21L-42-10L-34-6Q-28 3-40 0L-66-10Z',night)+path('M21-10H38L50-6Q55 0 44 0H21Z',night)+
    line('M-65-9L-39 2M21 1H50',white,3)+
    path('M-15-125Q-31-116-31-84L-25-65L15-69L15-112L7-122Z',blue)+
    line('M-13-112L13-89L39-103',blue,15)+line('M43-105l8-6',slate,9)+
    path('M-6-114L-3-132L15-131L11-113Z',slate)+
    path('M0-124Q-15-151 2-153L21-149L26-131H22V-123L11-121Z','#8eadcf')+
    path('M-8-128Q-18-157 7-159Q19-160 23-146L5-143L2-132Z',night)+line('M-8-143L32-148',blue,5)+
    path('M-20-126Q-39-129-44-88Q-42-77-19-79L-12-114Z',night)+
    line('M-36-91L-23-90M-20-121Q1-127-1-105M-20-75L7-78',ice,3));
}
function walk() {
  return cloud(134,49,1.3)+birds(652,40,1.13)+
    path('M0 62L88 44L244 101L379 67L520 100L637 77L701 90L901 35V222H0Z',far)+
    path('M0 101Q155 72 320 129L520 132L813 65L900 86V222H0Z',hill)+
    tree(95,179,1.6,dim)+tree(172,190,1.13)+tree(824,191,1.42,dim)+
    hedge(-54,170,1.72,mid)+hedge(727,176,1.67,mid)+
    repeat(17,i=>line(`M${i*56} 107L${i*56+56} 181M${i*56} 181L${i*56+56} 107`,dim,3))+
    line('M0 107H900M0 178H900',mid,7)+line('M0 103H900',tint,3)+
    rect(0,178,900,44,far)+rect(0,211,900,11,dim)+rect(0,211,900,11,hatch)+
    oval(511,189,115,6,hill)+
    line('M120 190H483',signal,4)+repeat(4,i=>dot(144+i*82,190,6,signal)+dot(144+i*82,190,2.8,sky))+
    walker(522,188,.97)+track(438,23,153,178);
}
function bicycle(x,y,k) {
  return group(x,y,k,
    [0,112].map(x=>ring(x,0,31,night,7)+ring(x,0,29,ice,1.7)+
      repeat(6,i=>rotate(i*30,line(`M${x} -28v56`,dim,1.2),x,0))+dot(x,0,5,ice)).join('')+
    line('M0 0L36-47L56 0H0M56 0L96-47H36M112 0L89-67H109Q119-63 110-56M36-47L31-59',blue,6)+
    line('M22-61H46M47-12L64 12M60 12H72',night,5)+dot(56,0,10,slate)+ring(56,0,9,ice,2));
}
function nightScene() {
  return rect(0,0,900,222,'#0c2040')+
    repeat(34,i=>dot((i*193+17)%895,(i*41+22)%113,(i%4+2)/4,ice))+
    dot(246,52,28,ice)+dot(258,42,26,'#0c2040')+spark(314,31,.57,ice)+spark(702,69,.75,ice)+
    path('M0 65Q122 54 217 119L288 80L457 136L640 93L682 115L860 51L900 69V222H0Z','#203e65')+
    [60,650,752].map((x,i)=>group(x,164,i===2?1.18:.84,
      path('M0 0V-52L52-91L115-52V0Z','#162f50')+rect(29,-43,19,23,ice)+line('M39-43v24M28-31h22',night,3)+rect(68,-39,24,39,night))).join('')+
    rect(0,157,900,65,night)+
    line('M0 121H900M0 156H900',night,5)+repeat(20,i=>rect(5+i*47,117,4,44,night))+
    path('M589 49L294 189H682L615 49Z','#3e8eff','opacity=".22"')+
    oval(496,188,205,15,'#3767a4')+oval(493,187,173,9,'#467bb9')+
    rect(581,31,8,154,night)+line('M585 44Q587 9 611 22L627 33',night,7)+
    oval(622,46,17,7,paper)+path('M597 46Q622 13 644 46Z','#3869a2')+line('M599 46H643',ice,3)+
    path('M605 51L306 182H706L637 51Z',ice,'opacity=".16"')+
    bicycle(360,146,1.23)+line('M88 189H255M722 181H805M270 210H534M672 201H761','#284c77',2);
}
function fan(x,y,k) {
  return group(x,y,k,dot(0,0,39,night)+ring(0,0,37,ice,1.7)+
    repeat(8,i=>rotate(i*45,path('M0 0Q-25-22-3-32L13-29Q-6-23 0 0',dim)))+
    dot(0,0,12,blue)+dot(0,0,5,paper));
}
function inside() {
  return cloud(0,72,2)+cloud(698,56,1.5)+birds(235,42,.8)+
    path('M0 129Q200 85 450 145Q624 66 900 129V222H0Z',far)+
    tree(240,192,1.35)+tree(639,189,1.01)+tree(694,183,1.37,dim)+
    hedge(80,190,1.4,dim)+hedge(635,190,1.59,hill)+
    rect(0,190,900,32,hill)+oval(448,193,237,12,dim)+
    rect(512,39,26,52,mid)+
    path('M308 188V93L438 18L568 93V188Z',tint)+path('M309 118V93L438 19L568 94V119L438 44Z',far)+
    line('M284 100L438 13L591 100',blue,13)+
    rect(355,72,166,106,night,8)+rect(362,79,152,83,slate,4)+rect(369,86,26,68,night,3)+
    rect(373,103,18,17,blue,2)+line('M378 94h8M378 129h8M378 140h8',ice,3)+mark(410,75,3.4,paper,ice)+
    rect(333,176,211,12,mid,3)+
    group(501,126,.86,rect(0,0,181,95,slate,7)+rect(4,7,174,85,night,7)+
      rect(0,9,175,75,hatch)+fan(47,48,.94)+fan(133,48,.94)+line('M7-5V99',dim,6)+
      line('M14 96H63M77 96H145',ice,4));
}
function appliance(x,y,k,logo) {
  return group(x,y,k,rect(0,0,157,64,mid,13)+rect(0,0,157,57,white,13)+rect(9,11,139,35,night,8)+
    (logo ? mark(50,-4,2.45) : repeat(5,i=>rect(19+i*21,20,15,15,dim,2)+rect(22+i*21,21,9,9,night,1)))+
    dot(134,28,4,ice));
}
function networks() {
  const island = group(135,109,1,
    path('M0 25L122 0L237 27V54L116 91L0 62Z',dim)+
    path('M0 25L122-7L237 27L116 62Z',tint)+path('M0 25L116 62V91L0 62Z',hatch)+
    line('M56 21l50 14l38-12M108 34V53',hill,3)+dot(108,52,5,blue));
  return cloud(20,62,1.65)+cloud(691,85,1.8)+
    path('M0 172L211 101L381 170L654 89L900 156V222H0Z',far)+
    path('M0 190L288 164L452 194L645 170L900 187V222H0Z',hill)+
    line('M14 209H102M394 189H492M641 205H808M831 205H851',mist,4)+
    island+group(391,0,1,island)+
    line('M252 81C307 2 593 2 648 81',signal,4,'stroke-dasharray="9 10"')+
    dot(450,23,6,signal)+
    line('M363 145Q450 205 539 145M363 126Q450 183 539 126',mid,4)+
    [135,149,160,167,167,160,149,135].map((y,i)=>line(`M${377+i*21} ${y}v-22`,mid,3)).join('')+
    appliance(175,80,1,false)+appliance(566,80,1,true)+
    group(450,78,1,dot(0,0,32,blue)+line('M-16 0H16M-5-11L-16 0L-5 11',paper,4));
}

function plant(x,y,k) {
  return group(x,y,k,
    path('M-4-37Q-55-43-56-86Q-15-82-4-37Z',mid)+path('M3-50Q0-102 41-114Q52-62 3-50Z',blue)+
    path('M4-37Q47-39 56-73Q26-84 4-37Z',mid)+path('M-5-69Q-47-91-30-136Q13-106-5-69Z',dim)+
    line('M-20-110L2-23M-34-65L0-27M27-91L0-41M37-62L5-35',ink,2.6)+
    path('M-34-43H34L24 0H-24Z',slate)+path('M-34-43H34L31-34H-31Z',blue)+path('M-13-34H31L24 0H-5Z',hatch));
}
function mac() {
  return rect(0,153,900,69,far)+line('M0 153H900',hill,2)+
    line('M75 0V115H284V0M178 0V115M75 58H284M614 0V115H825V0M718 0V115M614 58H825',far,10)+
    line('M70 119H289M611 119H829',hill,5)+oval(440,180,273,13,hill)+
    plant(240,168,.91)+
    path('M414 125H494L485 170L500 176H406L421 170Z',dim)+path('M419 158H487L485 170H421Z',hill)+
    rect(314,13,275,144,night,10)+rect(314,15,275,139,white,10)+
    rect(321,22,261,111,slate,4)+path('M321 120L366 83L403 102L474 55L530 83L582 45V133H321Z','#245797')+
    path('M321 127L384 109L437 116L504 89L556 109L582 94V133H321Z','#146be0')+
    rect(402,34,94,89,night,20)+mark(392,16,4.76)+dot(452,18,1,mid)+
    path('M380 183H513L529 197H367Z',white)+
    line('M370 198H526',dim,3)+repeat(11,i=>line(`M${384+i*12} 188h7`,dim,2))+
    oval(564,191,15,8,white)+
    line('M679 136Q714 130 704 151Q701 159 681 158',blue,7)+rect(624,127,60,48,blue,11)+
    rect(624,127,60,11,blue,3)+oval(654,128,29,4,night)+
    path('M627 136H637V162Q637 169 642 173Q628 172 627 163Z','#0053cd')+
    line('M641 112c-13-15 12-15 0-30M658 110c-10-13 9-16 0-30',dim,3);
}
function setup() {
  return cloud(66,61,1)+cloud(721,67,.86)+birds(206,82,.72)+
    path('M0 126L85 90L120 109L160 104L255 154L435 78L660 126L736 90L810 111L900 62V222H0Z',far)+
    path('M0 167L153 122L390 170L604 115L681 154L777 128L900 162V222H0Z',hill)+
    oval(449,192,287,13,dim)+
    path('M251 81L389 44L526 80L658 42L709 167L536 209L370 169L192 200Z',white,stroke(mid,3))+
    path('M389 44L526 80L536 209L370 169Z','#b4d0ef')+
    path('M211 180L259 91L365 63L352 158ZM546 88L648 59L689 159L554 190Z','#e5effd')+
    path('M420 53Q427 99 446 124L481 195L507 200L484 132Q451 82 463 63Z','#729cd3')+
    line('M320 118Q370 89 436 124T534 137L598 104',night,4,'stroke-dasharray="7 8"')+
    [[299,125],[472,139]].map(([x,y])=>group(x,y,1,dot(0,3,25,slate)+dot(0,0,25,'#0059db')+line('M-12 0L-3 9L13-9',paper,5))).join('')+
    oval(602,106,18,6,hill)+line('M602 106V18',night,5)+
    path('M605 18L670 38L605 60Z',blue)+spark(554,36)+spark(700,70,.72);
}
function rabbit(x,y,k) {
  return group(x,y,k,
    dot(-32,8,11,paper)+oval(-8,4,32,25,slate)+
    path('M-1-13Q15-37 25-20L21 15L5 24H-15Z',slate)+
    rotate(-35,oval(12,-47,8,28,slate)+oval(12,-47,3,20,ice),12,-23)+
    rotate(3,oval(21,-50,8,26,slate)+oval(21,-50,3,19,ice),21,-23)+
    oval(21,-16,20,17,slate)+dot(31,-20,3.8,paper)+dot(32,-20,2,night)+
    dot(41,-13,2.6,night)+oval(14,25,17,5,slate)+oval(-12,23,15,5,mid));
}
function search() {
  return cloud(113,71,1.1)+birds(709,53,.99)+
    path('M0 88Q152 41 260 78T545 73Q648 47 900 93V222H0Z',far)+
    tree(95,152,1.2,dim)+tree(208,177,1.11)+tree(802,153,1.13,dim)+
    repeat(18,i=>rect(i*54,116,7,46,tint))+line('M0 124H900M0 146H900',tint,7)+
    path('M0 151Q180 175 390 154T900 149V222H0Z',hill)+
    hedge(87,204,1.3,mid)+hedge(195,205,1,dim)+hedge(673,187,.91,dim)+hedge(738,203,1.25,mid)+
    repeat(16,i=>group(37+i*58,174+i%4*14,.73,line('M0 0l-6-12M0 0l5-14M0 0l12-7',mid,2)))+
    line('M490 143L604 199',night,32)+line('M511 153L606 200',blue,27)+line('M523 153L600 191',ice,3)+
    dot(422,110,94,night)+dot(422,110,86,'#d6edff')+dot(422,110,80,'#f5fbff')+
    path('M345 132Q417 116 498 134Q479 190 422 190Q363 189 345 132Z','#a8c8ef')+
    oval(420,155,49,6,dim)+rabbit(420,123,1.13)+
    line('M345 89Q354 51 397 35M451 184Q473 176 485 159',white,5)+
    track(280,55,332,123);
}
function database(x,y,k) {
  return group(x,y,k,
    repeat(3,i=>group(0,49-i*24,1,
      path('M-57 0V20C-57 44 57 44 57 20V0Z',i===2?'#006bff':'#0056c6')+
      path('M-24 16L-10 17V37L-24 36Z','#3985ec')+
      oval(0,0,57,17,i===2?'#6dbeff':ice)+dot(32,24,3,paper)+dot(42,22,3,paper))));
}
function packageScene() {
  return rect(0,171,900,51,far)+line('M0 170H900',hill,3)+
    oval(441,195,248,11,hill)+
    path('M284 94L392 48L629 83L537 128Z',slate)+
    path('M282 94L215 62L311 25L391 49Z',hill)+
    path('M390 49L455 19L686 44L629 83Z',dim)+
    database(529,46,1.09)+
    rotate(-7,rect(307,29,109,106,night,24)+mark(298,16,5.28),360,79)+
    path('M281 94L529 117V205L281 177Z',white)+
    path('M529 117L629 83V171L529 205Z',dim)+
    path('M529 117L629 83V171L529 205Z',hatch)+
    path('M281 94L529 117L462 159L220 134Z',hill)+
    path('M529 117L629 83L698 122L594 157Z',tint)+
    line('M282 95L529 117L629 83',mid,2)+
    line('M312 164L374 171M313 155L350 159',dim,4)+
    spark(711,64,1.1)+spark(736,43,.6)+spark(183,104,1);
}
function local() {
  return cloud(-3,67,1.6)+cloud(641,59,1.2)+birds(550,62,.87)+
    path('M0 79Q98 34 251 111T657 79L775 50L900 117V222H0Z',far)+
    path('M0 104Q164 66 340 157L528 165L812 71L900 99V222H0Z',hill)+
    house(477,173,.84)+tree(671,177,.98)+tree(766,163,1.17,dim)+tree(115,173,1.25,dim)+
    hedge(-31,179,1.45,mid)+hedge(643,178,1.52,dim)+hedge(791,180,1.23,mid)+
    rect(0,178,900,44,far)+path('M505 177H586L784 222H311Z',tint)+
    oval(380,194,219,11,hill)+
    mark(176,-97,15,ink,blue)+
    path('M236 180V187H296V180ZM416 180V187H476V180Z',slate)+
    path('M235 187L265 214H308L296 187ZM416 187L448 214H506L476 187Z',dots)+
    camera(262,107,.87)+spark(517,53,.92)+spark(550,35,.5);
}

function recognition() {
  const cat = group(450,109,1,
    path('M-71 88Q-65 24 0 16Q65 24 71 88Z',slate)+
    path('M-62-8L-59-73L-22-45Q0-51 22-45L59-73L62-8Q72 49 0 53Q-72 49-62-8Z',slate)+
    path('M-51-55L-32-39L-51-29ZM51-55L32-39L51-29Z',ice)+
    path('M0-14Q-9 10-35 14Q-34 49 0 52Q34 49 35 14Q9 10 0-14Z',paper)+
    oval(-29,-5,10,7,ice)+oval(29,-5,10,7,ice)+dot(-29,-5,4,night)+dot(29,-5,4,night)+
    path('M-8 12H8L0 20Z',night)+line('M0 19Q-5 28-12 23M0 19Q5 28 12 23',night,2.5)+
    line('M-28 18L-79 12M-28 24L-76 32M28 18L79 12M28 24L76 32',dim,2.5)+
    line('M-47 50Q0 72 47 50',blue,9)+dot(0,68,10,ice));
  return cloud(62,57,1.2)+cloud(641,71,1.4)+birds(555,43,.8)+
    path('M0 109Q193 38 400 121T900 73V222H0Z',far)+
    tree(160,205,1.4)+tree(743,186,1.12)+hedge(40,185,1.6,hill)+hedge(630,193,1.7,hill)+
    cat+rect(0,187,900,35,hill)+rect(0,197,900,25,dots)+
    oval(403,188,23,11,paper)+oval(497,188,23,11,paper)+track(354,21,192,151)+
    dot(546,172,19,blue)+line('M537 172l6 6 12-13',paper,4);
}
const scenes = {recognition, passing, continuity, memory, visitor, languages, stream, priority, walk, nightScene, inside, networks, mac, setup, search, packageScene, local};
function render(scene) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="222" viewBox="0 0 900 222" stroke-linecap="round" stroke-linejoin="round">
${palette}
${rect(0,0,900,222,sky)}${scene()}
</svg>\n`;
}

// Generating a preview is read-only. Only --write materializes the selected docs assets.
const [mode, name, ...extra] = process.argv.slice(2);
if (extra.length || (mode !== '--preview' && name !== undefined))
  throw Error('Expected one operation. Only --preview takes a topic.');
if (mode === '--list') {
  console.log(Object.keys(scenes).join('\n'));
} else if (mode === '--preview') {
  if (!Object.hasOwn(scenes, name)) throw Error('Unknown topic. See --list or keep the release text-only.');
  process.stdout.write(render(scenes[name]));
} else if (mode === '--write' || mode === '--check') {
  const files = Object.entries(topics).map(([tag, [topic, alt]]) => {
    if (!/^v\d+\.\d+\.\d+$/.test(tag) || !Object.hasOwn(scenes, topic) || !alt?.trim())
      throw Error(`Check illustration selection for ${tag}`);
    return [join(output, tag + '.svg'), render(scenes[topic])];
  });
  if (mode === '--write') mkdirSync(output, { recursive: true });
  for (const [file, svg] of files) {
    if (mode === '--write') writeFileSync(file, svg);
    else if (readFileSync(file, 'utf8') !== svg) throw Error(`Stale illustration: ${file}`);
  }
  console.log(`${files.length} illustrations ${mode === '--write' ? 'written' : 'verified'}`);
} else {
  throw Error('Use --list, --preview TOPIC, --write or --check.');
}
