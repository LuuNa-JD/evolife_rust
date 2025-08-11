use bevy::prelude::*;
use bevy::audio::{AudioPlayer, AudioSource, PlaybackSettings}; 
use bevy::audio::Volume;
use rand::prelude::IndexedRandom;
use bevy::input::mouse::MouseWheel;
use burn::prelude::*;
use burn::tensor::Tensor;
use burn::tensor::activation::relu;
use burn_autodiff::Autodiff;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{Adam, AdamConfig, Optimizer};
use burn::optim::adaptor::OptimizerAdaptor;
use burn::optim::GradientsParams;
use std::sync::Mutex;
use std::f32::consts::PI;
use hound;
use std::sync::Arc;
use std::cmp::Ordering;
use burn_tch::{LibTorch, LibTorchDevice};
use std::collections::HashMap;

// Structure pour stocker les données audio générées
#[derive(Clone)]
struct GeneratedAudio {
    samples: Vec<f32>,
}

fn state_to_key(state: &[f32; 17]) -> [i32; 17] {
    let mut arr = [0i32; 17];
    for i in 0..17 {
        arr[i] = (state[i] * 100.0) as i32;
    }
    arr
}

impl GeneratedAudio {
    fn new(binary_sequence: &[u8], sample_rate: f32, bit_duration: f32, language_genes: &LanguageGenes) -> Self {
        let total_duration = binary_sequence.len() as f32 * bit_duration;
        let total_samples = (sample_rate * total_duration) as usize;
        let mut samples = Vec::with_capacity(total_samples);
        let rhythm_cycle_len = language_genes.rhythm_pattern.len();
        for (bit_index, &bit) in binary_sequence.iter().enumerate() {
            let rhythm_modifier = language_genes.rhythm_pattern[bit_index % rhythm_cycle_len];
            let bit_duration = bit_duration * rhythm_modifier;
            let samples_per_bit = (sample_rate * bit_duration) as usize;
            let base_freq = if bit == 0 { BASE_FREQ } else { BASE_FREQ * 2.0 };
            let frequency = base_freq * language_genes.frequency_modifier;
            for i in 0..samples_per_bit {
                let t = i as f32 / sample_rate;
                let envelope = (1.0 - (i as f32 / samples_per_bit as f32)).powf(2.0);
                let mut sample = envelope * (2.0 * PI * frequency * t).sin();
                if language_genes.tone_complexity > 0.3 {
                    sample += envelope * 0.3 * language_genes.tone_complexity * (2.0 * PI * frequency * 2.0 * t).sin();
                }
                if language_genes.tone_complexity > 0.7 {
                    sample += envelope * 0.2 * language_genes.tone_complexity * (2.0 * PI * frequency * 3.0 * t).sin();
                }
                samples.push(sample * 0.4);
            }
        }
        Self { samples }
    }
}

// Composant pour stocker l'évolution du langage de chaque agent
#[derive(Component, Clone)]
struct LanguageGenes {
    frequency_modifier: f32,    // Modifie la fréquence de base
    rhythm_pattern: Vec<f32>,   // Pattern rythmique (durée de chaque bit)
    tone_complexity: f32,       // Complexité tonale (harmoniques)
    communication_preference: f32, // Tendance à communiquer
}

impl Default for LanguageGenes {
    fn default() -> Self {
        Self {
            frequency_modifier: 1.0 + (fastrand::f32() - 0.5) * 0.4, // ±20% variation
            rhythm_pattern: vec![1.0, 1.2, 0.8, 1.1], // Pattern rythmique de base
            tone_complexity: fastrand::f32() * 0.5 + 0.5, // 0.5 à 1.0
            communication_preference: fastrand::f32(),
        }
    }
}

impl LanguageGenes {
    fn mutate(&mut self) {
        let mutation_rate = 0.1;
        if fastrand::f32() < mutation_rate {
            self.frequency_modifier *= 1.0 + (fastrand::f32() - 0.5) * 0.2;
            self.frequency_modifier = self.frequency_modifier.clamp(0.5, 2.0);
        }
        if fastrand::f32() < mutation_rate {
            for rhythm in &mut self.rhythm_pattern {
                *rhythm *= 1.0 + (fastrand::f32() - 0.5) * 0.3;
                *rhythm = rhythm.clamp(0.5, 2.0);
            }
        }
        if fastrand::f32() < mutation_rate {
            self.tone_complexity += (fastrand::f32() - 0.5) * 0.2;
            self.tone_complexity = self.tone_complexity.clamp(0.1, 1.0);
        }
        if fastrand::f32() < mutation_rate {
            self.communication_preference += (fastrand::f32() - 0.5) * 0.2;
            self.communication_preference = self.communication_preference.clamp(0.0, 1.0);
        }
    }
    fn inherit_from(parent1: &LanguageGenes, parent2: &LanguageGenes) -> Self {
        let mut child = Self {
            frequency_modifier: (parent1.frequency_modifier + parent2.frequency_modifier) / 2.0,
            rhythm_pattern: parent1.rhythm_pattern.iter()
                .zip(&parent2.rhythm_pattern)
                .map(|(r1, r2)| (r1 + r2) / 2.0)
                .collect(),
            tone_complexity: (parent1.tone_complexity + parent2.tone_complexity) / 2.0,
            communication_preference: (parent1.communication_preference + parent2.communication_preference) / 2.0,
        };
        for _ in 0..2 { child.mutate(); } // mutation double à la naissance !
        child
    }
    fn generate_message(&self, context: MessageContext) -> Vec<u8> {
        let base_length = match context {
            MessageContext::FoodFound => 3,
            MessageContext::DangerWarning => 4,
            MessageContext::Social => 2,
            MessageContext::Reproduction => 5,
        };
        let mut message = Vec::new();
        let complexity_factor = (self.tone_complexity * 3.0) as usize + 1;
        for i in 0..base_length {
            let bit = if (i as f32 * self.frequency_modifier + self.communication_preference) % 2.0 > 1.0 {
                1
            } else {
                0
            };
            message.push(bit);
            if i < complexity_factor {
                let extra_bit = ((i as f32 * self.tone_complexity * 10.0) % 2.0) as u8;
                message.push(extra_bit);
            }
        }
        message
    }
}



// Contexte pour différents types de messages
#[derive(Clone, Copy, Debug, PartialEq)]
enum MessageContext {
    FoodFound,
    DangerWarning,
    Social,
    Reproduction,
}

// Événement de communication amélioré
#[derive(Clone)]
struct CommunicationEvent {
    pos: Vec2,
    sequence: Vec<u8>,
    audio: GeneratedAudio,
    context: MessageContext,
    speaker_id: u32,
    language_genes: LanguageGenes,
}

#[derive(Resource, Default)]
struct CommunicationEvents(Vec<CommunicationEvent>);

// Statistiques de communication pour l'évolution
#[derive(Component, Default, Clone)]
struct CommunicationStats {
    messages_sent: u32,
    messages_received: u32,
    successful_interactions: u32,
    language_similarity_score: f32,
}

const GRID_SIZE: usize = 200;
const CELL_SIZE: f32 = 10.0;
const AGENT_INIT: usize = 10;
const FOOD_INIT: usize = 50;
const DANGER_INIT: usize = 10;
const LR: f64 = 0.001;
const REPRODUCTION_COST: f32 = 50.0;
const REPRODUCTION_COOLDOWN: f32 = 50.0;
const HUNGER_DECREASE: f32 = 0.5;
const ENERGY_DECREASE: f32 = 0.2;
const COMMUNICATION_RADIUS: f32 = 80.0;
const MAX_AGENTS: usize = 100;
const SOUND_DURATION: f32 = 0.1;
const BASE_FREQ: f32 = 440.0;
const SAMPLE_RATE: f32 = 44100.0;

type InferenceBackend = LibTorch<f32>; 
type TrainingBackend = Autodiff<InferenceBackend>;

#[derive(Component, Clone)]
struct Agent {
    hunger: f32,
    energy: f32,
    age: u32,
    alive: bool,
    last_sound: Vec<u8>,
    reproduce_cooldown: f32,
    sound_cooldown: f32,
    language_genes: LanguageGenes,
    communication_stats: CommunicationStats,
    last_seen_danger: Option<u32>,
    last_heard_danger: Option<u32>,
    prev_danger_dist: f32,
}

impl Default for Agent {
    fn default() -> Self {
        Self {
            hunger: 150.0,
            energy: 100.0,
            age: 0,
            alive: true,
            last_sound: vec![0, 0],
            reproduce_cooldown: 0.0,
            sound_cooldown: 0.0,
            language_genes: LanguageGenes::default(),
            communication_stats: CommunicationStats::default(),
            last_seen_danger: None,
            last_heard_danger: None,
            prev_danger_dist: 1.0,
        }
    }
}

#[derive(Component)]
struct Ennemy;

#[derive(Component)]
struct Velocity(Vec2);

#[derive(Component)]
struct Food;

#[derive(Resource)]
struct RLNet {
    inner: Mutex<RLNetInner>,
}

struct RLNetInner {
    net: DQN<TrainingBackend>,
    target_net: DQN<TrainingBackend>,
    opt: OptimizerAdaptor<Adam, DQN<TrainingBackend>, TrainingBackend>,
    buffer: ReplayBuffer,
    agent_count: usize,
    device: LibTorchDevice,
    step: u32,
    target_update_freq: u32,
    state_visits: HashMap<[i32; 17], usize>,
}

#[derive(Module, Debug)]
pub struct DQN<B: Backend> {
    linear1: Linear<B>,
    linear2: Linear<B>,
    linear3: Linear<B>,
    linear4: Linear<B>,
    linear5: Linear<B>,
}

#[derive(Resource)]
struct StepTimer(Timer);

#[derive(Resource)]
struct AudioGenerator {
    sample_rate: f32,
}

impl Default for AudioGenerator {
    fn default() -> Self {
        Self { sample_rate: SAMPLE_RATE }
    }
}

impl<B: Backend> DQN<B> {
    pub fn new(state_dim: usize, action_dim: usize, device: &B::Device) -> Self {
        let linear1 = LinearConfig::new(state_dim, 256).init(device);
        let linear2 = LinearConfig::new(256, 256).init(device);
        let linear3 = LinearConfig::new(256, 128).init(device);
        let linear4 = LinearConfig::new(128, 64).init(device);
        let linear5 = LinearConfig::new(64, action_dim).init(device);
        Self {
            linear1,
            linear2,
            linear3,
            linear4,
            linear5,
        }
    }

    pub fn forward(&self, state: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = relu(self.linear1.forward(state));
        let x = relu(self.linear2.forward(x));
        let x = relu(self.linear3.forward(x));
        let x = relu(self.linear4.forward(x));
        self.linear5.forward(x)
    }
}

struct Experience {
    state: [f32; 17], // Updated to 14 elements
    action: usize,
    reward: f32,
    next_state: [f32; 17], // Updated to 14 elements
    done: bool,
}

struct ReplayBuffer {
    data: Vec<Experience>,
    capacity: usize,
}

impl ReplayBuffer {
    fn new(capacity: usize) -> Self {
        Self {
            data: Vec::new(),
            capacity,
        }
    }

    fn push(&mut self, exp: Experience) {
        if self.data.len() >= self.capacity {
            self.data.remove(0);
        }
        self.data.push(exp);
    }

    fn sample(&self, batch_size: usize) -> Vec<&Experience> {
        let mut rng = rand::rng();
        self.data.choose_multiple(&mut rng, batch_size).collect()
    }
}

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .insert_resource(RLNet {
            inner: Mutex::new(RLNetInner {
            net: DQN::<TrainingBackend>::new(17, 8, &LibTorchDevice::Cuda(0)),
            target_net: DQN::<TrainingBackend>::new(17, 8, &LibTorchDevice::Cuda(0)),
            opt: AdamConfig::new().init::<TrainingBackend, DQN<TrainingBackend>>(),
            buffer: ReplayBuffer::new(10000), // buffer plus large !
            agent_count: AGENT_INIT,
            device: LibTorchDevice::Cuda(0),
            step: 0,
            target_update_freq: 200,
            state_visits: HashMap::new(),
        }),
        })
        .insert_resource(StepTimer(Timer::from_seconds(0.2, TimerMode::Repeating)))
        .insert_resource(AudioGenerator::default())
        .insert_resource(CommunicationEvents::default())
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                camera_zoom_system,
                camera_keyboard_move_system,
                move_entities_system,
                bounce_entities_system,
                play_sounds_system.before(agent_rl_system),
                agent_rl_system,
                agent_listen_system,
                agent_rl_learn_system
            ),
        )
        .add_systems(Update, cleanup_audio_players)
        .run();
}

// ---- Bevy Systems: Camera, Movement, Bounce ----
fn move_entities_system(
    mut query: Query<(&mut Transform, &Velocity), With<Ennemy>>,
    time: Res<Time>,
) {
    for (mut transform, velocity) in &mut query {
        transform.translation.x += velocity.0.x * time.delta().as_secs_f32();
        transform.translation.y += velocity.0.y * time.delta().as_secs_f32();
    }
}

fn camera_zoom_system(
    mut query: Query<&mut Transform, With<Camera2d>>,
    mut scroll_evr: EventReader<MouseWheel>,
) {
    let mut zoom_delta = 0.0;
    for ev in scroll_evr.read() {
        zoom_delta += ev.y;
    }
    if zoom_delta != 0.0 {
        for mut transform in &mut query {
            let scale_factor = 1.1_f32.powf(-zoom_delta);
            let new_scale = (transform.scale * scale_factor).clamp(Vec3::splat(0.2), Vec3::splat(3.0));
            transform.scale = new_scale;
        }
    }
}

fn camera_keyboard_move_system(
    keyboard_input: Res<ButtonInput<KeyCode>>,
    mut query: Query<&mut Transform, With<Camera2d>>,
    time: Res<Time>,
) {
    let mut direction = Vec2::ZERO;
    if keyboard_input.pressed(KeyCode::ArrowLeft) {
        direction.x -= 1.0;
    }
    if keyboard_input.pressed(KeyCode::ArrowRight) {
        direction.x += 1.0;
    }
    if keyboard_input.pressed(KeyCode::ArrowUp) {
        direction.y += 1.0;
    }
    if keyboard_input.pressed(KeyCode::ArrowDown) {
        direction.y -= 1.0;
    }
    if direction != Vec2::ZERO {
        let speed = 500.0;
        for mut transform in &mut query {
            transform.translation.x += direction.x * speed * time.delta().as_secs_f32();
            transform.translation.y += direction.y * speed * time.delta().as_secs_f32();
        }
    }
}

fn bounce_entities_system(
    mut query: Query<(&mut Transform, Option<&mut Velocity>), Or<(With<Agent>, With<Ennemy>)>>,
) {
    let half_size = (GRID_SIZE as f32 * CELL_SIZE) / 2.0;
    for (mut transform, mut velocity_opt) in &mut query {
        if transform.translation.x < -half_size {
            transform.translation.x = -half_size;
            if let Some(ref mut velocity) = velocity_opt {
                velocity.0.x = velocity.0.x.abs();
            }
        }
        if transform.translation.x > half_size {
            transform.translation.x = half_size;
            if let Some(ref mut velocity) = velocity_opt {
                velocity.0.x = -velocity.0.x.abs();
            }
        }
        if transform.translation.y < -half_size {
            transform.translation.y = -half_size;
            if let Some(ref mut velocity) = velocity_opt {
                velocity.0.y = velocity.0.y.abs();
            }
        }
        if transform.translation.y > half_size {
            transform.translation.y = half_size;
            if let Some(ref mut velocity) = velocity_opt {
                velocity.0.y = -velocity.0.y.abs();
            }
        }
    }
}

// ---- Setup/Assets ----
fn setup(mut commands: Commands, asset_server: Res<AssetServer>, rl: Res<RLNet>) {
    let rl_inner = rl.inner.lock().unwrap();
commands.spawn((
    Sprite::from_image(asset_server.load("background.png")),
    Transform::from_xyz(0.0, 0.0, 0.0).with_scale(Vec3::splat(2.0)),
    Name::new("Background"),
));
    commands.spawn((
        Camera2d,
        Transform::from_scale(Vec3::splat(2.0)),
    ));
    for _ in 0..rl_inner.agent_count {
        let pos = random_grid_position();
        spawn_agent(&mut commands, &asset_server, pos, None);
    }
    for _ in 0..FOOD_INIT {
        let pos = random_grid_position();
        spawn_food(&mut commands, &asset_server, pos);
    }
    for _ in 0..DANGER_INIT {
        let pos = random_grid_position();
        spawn_danger(&mut commands, &asset_server, pos);
    }
}

fn random_grid_position() -> Vec2 {
    let x = fastrand::usize(0..GRID_SIZE) as f32 * CELL_SIZE - ((GRID_SIZE as f32 * CELL_SIZE) / 2.0);
    let y = fastrand::usize(0..GRID_SIZE) as f32 * CELL_SIZE - ((GRID_SIZE as f32 * CELL_SIZE) / 2.0);
    Vec2::new(x, y)
}

fn spawn_agent(
    commands: &mut Commands,
    asset_server: &Res<AssetServer>,
    position: Vec2,
    language_genes: Option<LanguageGenes>,
) {
    println!("Spawning agent at position: {:?}", position);
    let genes = language_genes.unwrap_or_default();
    commands.spawn((
        Sprite::from_image(asset_server.load("agent.png")),
        Transform::from_xyz(position.x, position.y, 1.0).with_scale(Vec3::splat(1.0)),
        Agent {
            language_genes: genes,
            ..Default::default()
        },
    ));
}


fn spawn_food(commands: &mut Commands, asset_server: &Res<AssetServer>, position: Vec2) {
    let food_images = ["food1.png", "food2.png", "food3.png", "food4.png"];
    let chosen = food_images.choose(&mut rand::rng()).unwrap_or(&"food1.png");
    commands.spawn((
        Sprite::from_image(asset_server.load(*chosen)),
        Transform::from_xyz(position.x, position.y, 2.0).with_scale(Vec3::splat(1.0)),
        Food,
    ));
}

fn spawn_danger(commands: &mut Commands, asset_server: &Res<AssetServer>, position: Vec2) {
    let danger_images = ["ennemy1.png", "ennemy2.png", "ennemy4.png", "ennemy5.png"];
    let chosen = danger_images.choose(&mut rand::rng()).unwrap_or(&"ennemy1.png");
    commands.spawn((
        Sprite::from_image(asset_server.load(*chosen)),
        Transform::from_xyz(position.x, position.y, 2.0).with_scale(Vec3::splat(1.0)),
        Ennemy,
        Velocity(
            Vec2::new(fastrand::f32() - 0.5, fastrand::f32() - 0.5)
                .normalize_or_zero()
                * 30.0,
        ),
    ));
}

fn agent_rl_system(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut param_set: ParamSet<(
        Query<(Entity, &mut Agent, &mut Transform)>,
        Query<(Entity, &Transform), With<Food>>,
        Query<(Entity, &Transform), With<Ennemy>>,
        Query<(Entity, &Agent, &Transform), With<Agent>>,
    )>,
    mut communication_events: ResMut<CommunicationEvents>,
    rl: Res<RLNet>,
    audio_generator: Res<AudioGenerator>,
    mut step_timer: ResMut<StepTimer>,
    time: Res<Time>,
) {
    if !step_timer.0.tick(time.delta()).just_finished() {
        return;
    }
    let mut rl_inner = rl.inner.lock().unwrap();
    rl_inner.step += 1;
    let current_tick = rl_inner.step;
    let mut remove_agents = Vec::new();
    let mut spawn_agents = Vec::new();

    let food_positions: Vec<_> = param_set.p1().iter().map(|(entity, tf)| (entity, tf.translation.xy())).collect();
    let danger_positions: Vec<_> = param_set.p2().iter().map(|(entity, tf)| (entity, tf.translation.xy())).collect();
    let sounds_now: Vec<_> = communication_events.0.clone();
    let all_agents: Vec<(Entity, Agent, Vec2)> = param_set.p3().iter().map(|(entity, agent, tf)| (entity, (*agent).clone(), tf.translation.xy())).collect();

    let agent_alive_count = param_set.p0().iter().filter(|(_, a, _)| a.alive).count();

    for (entity, mut agent, mut tf) in param_set.p0().iter_mut() {
        let current_agents = agent_alive_count;
        if !agent.alive { continue; }
        if agent.reproduce_cooldown > 0.0 {
            agent.reproduce_cooldown -= step_timer.0.duration().as_secs_f32();
        }
        if agent.sound_cooldown > 0.0 {
            agent.sound_cooldown -= step_timer.0.duration().as_secs_f32();
        }

        // --- Danger tracking ---
        // Cherche danger le plus proche
        let pos = tf.translation.xy();
        let nearest_danger = danger_positions
            .iter()
            .map(|(_, dpos)| (*dpos, (*dpos - pos).length()))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
        let nearest_danger_dist = nearest_danger.map(|(_, dist)| dist).unwrap_or(1000.0) / 1000.0; // normalisé
        // Sauve la mémoire
        if let Some((_, dist)) = nearest_danger {
            if dist < COMMUNICATION_RADIUS {
                agent.last_seen_danger = Some(current_tick);
            }
        }

        // RL STATE :
        let state = agent_state_rl(
            &*agent,
            &*tf,
            &food_positions,
            &danger_positions,
            &sounds_now,
            current_tick,
        );

        let state_key = state_to_key(&state);
        let visits = rl_inner.state_visits.entry(state_key).or_insert(0);
        *visits += 1;
        let novelty = 1.0 / (*visits as f32).sqrt();
        let mut reward = 0.05 * novelty;
        let total_decay_steps = 10000;
        let epsilon = 0.1 + 0.9 * (-(rl_inner.step as f32) / total_decay_steps as f32).exp();
        let action = if fastrand::f32() < epsilon {
            fastrand::usize(0..8)
        } else {
            let state_vec = state.to_vec();
            let state_tensor = TensorData::new(state_vec, &[1, 17]);
            let s = Tensor::<TrainingBackend, 2>::from_floats(state_tensor, &rl_inner.device);
            let q_values = rl_inner.net.forward(s);
            let q_arr = q_values.to_data().into_vec::<f32>();
            let (best_a, _) = q_arr.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
            best_a
        };

        // ==== Reward shaping danger/fuite ====
        let prev_danger_dist = agent.prev_danger_dist;
        let now_danger_dist = nearest_danger_dist;
        let mut done = false;
        reward += agent.communication_stats.language_similarity_score;
        agent.communication_stats.language_similarity_score = 0.0;

        // +0.1 si s'éloigne d'un danger proche
        if prev_danger_dist < 0.2 && now_danger_dist > prev_danger_dist + 0.01 {
            reward += 0.15;
        }
        // -0.2 s'il se rapproche du danger
        if now_danger_dist < prev_danger_dist && now_danger_dist < 0.2 {
            reward -= 0.2;
        }
        agent.prev_danger_dist = now_danger_dist;

        let move_delta = match action {
            0 => Some(Vec2::new(0., CELL_SIZE)),
            1 => Some(Vec2::new(0., -CELL_SIZE)),
            2 => Some(Vec2::new(-CELL_SIZE, 0.)),
            3 => Some(Vec2::new(CELL_SIZE, 0.)),
            _ => None,
        };
        if let Some(delta) = move_delta {
            tf.translation.x = (tf.translation.x + delta.x).clamp(-(GRID_SIZE as f32) / 2.0 * CELL_SIZE, (GRID_SIZE as f32) / 2.0 * CELL_SIZE);
            tf.translation.y = (tf.translation.y + delta.y).clamp(-(GRID_SIZE as f32) / 2.0 * CELL_SIZE, (GRID_SIZE as f32) / 2.0 * CELL_SIZE);
            agent.energy -= ENERGY_DECREASE;
        }

        if action == 4 {
            for (food_entity, food_tf) in &food_positions {
                if (*food_tf - tf.translation.xy()).length() < CELL_SIZE * 0.6 {
                    reward += 2.0;
                    agent.hunger = (agent.hunger + 30.0).min(150.0);
                    commands.entity(*food_entity).despawn();
                    spawn_food(&mut commands, &asset_server, random_grid_position());
                    break;
                }
            }
            agent.energy -= 0.5;
        }
        if action == 5 && agent.hunger > 100.0 && agent.energy > 80.0 && agent.reproduce_cooldown <= 0.0 && agent.age > 50 && current_agents < MAX_AGENTS {
            reward += 0.2;
            agent.energy -= REPRODUCTION_COST;
            agent.hunger -= REPRODUCTION_COST;
            let nearby_agent = all_agents.iter()
                .filter(|(e, a, pos)| *e != entity && a.alive && (*pos - tf.translation.xy()).length() < COMMUNICATION_RADIUS)
                .min_by(|a, b| (a.2 - tf.translation.xy()).length().partial_cmp(&(b.2 - tf.translation.xy()).length()).unwrap());
            let child_genes = if let Some((_, nearby_agent, _)) = nearby_agent {
                LanguageGenes::inherit_from(&agent.language_genes, &nearby_agent.language_genes)
            } else {
                let mut genes = agent.language_genes.clone();
                genes.mutate();
                genes
            };
            spawn_agents.push((tf.translation.xy(), child_genes));
            agent.reproduce_cooldown = REPRODUCTION_COOLDOWN;
        }
        if (action == 6 || action == 7) && agent.sound_cooldown <= 0.0 {
            agent.sound_cooldown = 0.5;
            let context = if action == 6 {
                MessageContext::Social
            } else {
                if danger_positions.iter().any(|(_, pos)| (*pos - tf.translation.xy()).length() < CELL_SIZE * 2.0) {
                    MessageContext::DangerWarning
                } else if agent.hunger < 50.0 {
                    MessageContext::FoodFound
                } else if agent.hunger > 100.0 && agent.energy > 80.0 && agent.reproduce_cooldown <= 0.0 {
                    MessageContext::Reproduction
                } else {
                    MessageContext::Social
                }
            };
            let sequence = agent.language_genes.generate_message(context);
            let audio = GeneratedAudio::new(&sequence, audio_generator.sample_rate, SOUND_DURATION, &agent.language_genes);
            agent.last_sound = sequence.clone();
            agent.communication_stats.messages_sent += 1;
            communication_events.0.push(CommunicationEvent {
                pos: tf.translation.xy(),
                sequence,
                audio,
                context,
                speaker_id: entity.index(),
                language_genes: agent.language_genes.clone(),
            });
        }

        // Punition si TROP proche d’un danger
        for (_d_entity, danger_pos) in &danger_positions {
            if (*danger_pos - tf.translation.xy()).length() < CELL_SIZE * 0.6 {
                reward -= 10.0;
                agent.alive = false;
                done = true;
                break;
            }
        }

        agent.hunger -= HUNGER_DECREASE;
        agent.energy -= 0.1;
        agent.age += 1;

        if is_at_border(&tf) {
            reward -= 0.5;
        }
        if agent.hunger <= 0.0 || agent.energy <= 0.0 || agent.age > 300 {
            reward -= 3.0;
            agent.alive = false;
            done = true;
        }

        let next_state = agent_state_rl(&*agent, &*tf, &food_positions, &danger_positions, &sounds_now, current_tick);
        rl_inner.buffer.push(Experience {
            state,
            action,
            reward,
            next_state,
            done,
        });

        if !agent.alive {
            remove_agents.push(entity);
        }
    }
    for entity in remove_agents {
        commands.entity(entity).despawn();
    }
    for (pos, child_genes) in spawn_agents {
        spawn_agent(&mut commands, &asset_server, pos, Some(child_genes));
    }
}

fn agent_listen_system(
    mut agents: Query<(Entity, &mut Agent, &Transform)>,
    communication_events: Res<CommunicationEvents>,
) {
    for (entity, mut agent, tf) in &mut agents {
        for event in &communication_events.0 {
            if (tf.translation.xy() - event.pos).length() < COMMUNICATION_RADIUS && event.speaker_id != entity.index() {
                // -- SIMILARITÉ + PROPAGATION du message de danger
                let similarity = if !event.sequence.is_empty() && !agent.last_sound.is_empty() {
                    let min_len = event.sequence.len().min(agent.last_sound.len());
                    let matches = event.sequence.iter().take(min_len).zip(agent.last_sound.iter().take(min_len))
                        .filter(|(a, b)| a == b).count();
                    matches as f32 / min_len as f32
                } else { 0.0 };
                agent.communication_stats.messages_received += 1;
                agent.communication_stats.language_similarity_score = similarity;
                let is_relevant = match event.context {
                    MessageContext::FoodFound => agent.hunger < 50.0,
                    MessageContext::DangerWarning => agent.hunger > 100.0 && agent.energy > 80.0,
                    MessageContext::Social => true,
                    MessageContext::Reproduction => agent.hunger > 100.0 && agent.energy > 80.0 && agent.reproduce_cooldown <= 0.0,
                };
                // Propagation mémoire du danger : si le message entendu est un DANGER, on enregistre le tick !
                if event.context == MessageContext::DangerWarning {
                    agent.last_heard_danger = Some(event.speaker_id); // Tu peux aussi utiliser le tick courant si tu veux
                }
                if is_relevant && similarity > 0.8 {
                    agent.communication_stats.successful_interactions += 1;
                    agent.energy = (agent.energy + 2.0).min(100.0);
                    agent.hunger = (agent.hunger + 1.0).min(150.0);
                    agent.communication_stats.language_similarity_score += 0.2;
                    // Mimétisme : adapte un peu les gènes de langage vers le locuteur
                    let mut genes = agent.language_genes.clone();
                    genes.frequency_modifier = (genes.frequency_modifier * 0.9) + (event.language_genes.frequency_modifier * 0.1) + (fastrand::f32() - 0.5) * 0.02;
                    for (i, rhythm) in genes.rhythm_pattern.iter_mut().enumerate() {
                        if let Some(ev_r) = event.language_genes.rhythm_pattern.get(i) {
                            *rhythm = (*rhythm * 0.8) + (*ev_r * 0.2) + (fastrand::f32() - 0.5) * 0.03;
                        }
                    }
                    genes.tone_complexity = (genes.tone_complexity * 0.9) + (event.language_genes.tone_complexity * 0.1) + (fastrand::f32() - 0.5) * 0.01;
                    genes.communication_preference = (genes.communication_preference * 0.9) + (event.language_genes.communication_preference * 0.1) + (fastrand::f32() - 0.5) * 0.01;
                    genes.frequency_modifier = genes.frequency_modifier.clamp(0.5, 2.0);
                    genes.tone_complexity = genes.tone_complexity.clamp(0.1, 1.0);
                    genes.communication_preference = genes.communication_preference.clamp(0.0, 1.0);
                    for rhythm in &mut genes.rhythm_pattern {
                        *rhythm = rhythm.clamp(0.5, 2.0);
                    }
                    agent.language_genes = genes;
                }
            }
        }
    }
}

fn is_at_border(tf: &Transform) -> bool {
    let half_size = (GRID_SIZE as f32 / 2.0) * CELL_SIZE;
    tf.translation.x.abs() >= half_size || tf.translation.y.abs() >= half_size
}

fn agent_state_rl(
    agent: &Agent,
    tf: &Transform,
    foods: &[(Entity, Vec2)],
    dangers: &[(Entity, Vec2)],
    sounds: &[CommunicationEvent],
    current_tick: u32,
) -> [f32; 17] {
    let pos = tf.translation.xy();
    let nearest_food = foods.iter().min_by(|a, b| {
        let dist_a = (a.1 - pos).length();
        let dist_b = (b.1 - pos).length();
        dist_a.partial_cmp(&dist_b).unwrap()
    });
    let (nearest_food_dist, sin_angle_food, cos_angle_food) = if let Some((_, food_pos)) = nearest_food {
        let dir = *food_pos - pos;
        let dist = dir.length();
        let angle = dir.y.atan2(dir.x);
        (dist / 1000.0, angle.sin(), angle.cos())
    } else {
        (1.0, 0.0, 0.0)
    };
    let nearest_danger = dangers.iter().min_by(|a, b| {
        let dist_a = (a.1 - pos).length();
        let dist_b = (b.1 - pos).length();
        dist_a.partial_cmp(&dist_b).unwrap()
    });
    let (nearest_danger_dist, sin_angle_danger, cos_angle_danger) = if let Some((_, danger_pos)) = nearest_danger {
        let dir = *danger_pos - pos;
        let dist = dir.length();
        let angle = dir.y.atan2(dir.x);
        (dist / 1000.0, angle.sin(), angle.cos())
    } else {
        (1.0, 0.0, 0.0)
    };
    let heard_sound = sounds.iter().any(|s| (s.pos - pos).length() < COMMUNICATION_RADIUS) as u8 as f32;

    // Mémoire : a-t-il VU un danger dans les 10 derniers ticks ?
    let recent_seen_danger = agent.last_seen_danger.map_or(0.0, |tick| if (current_tick - tick) < 10 { 1.0 } else { 0.0 });
    // Mémoire : a-t-il ENTENDU un danger dans les 10 derniers ticks ?
    let recent_heard_danger = agent.last_heard_danger.map_or(0.0, |tick| if (current_tick - tick) < 10 { 1.0 } else { 0.0 });

    [
        pos.x / (GRID_SIZE as f32 * CELL_SIZE / 2.0),
        pos.y / (GRID_SIZE as f32 * CELL_SIZE / 2.0),
        agent.hunger / 150.0,
        agent.energy / 100.0,
        (agent.age as f32) / 300.0,
        agent.last_sound.get(0).copied().unwrap_or(0) as f32 / 1.0,
        agent.last_sound.get(1).copied().unwrap_or(0) as f32 / 1.0,
        nearest_food_dist,
        sin_angle_food,
        cos_angle_food,
        nearest_danger_dist,
        sin_angle_danger,
        cos_angle_danger,
        heard_sound,
        recent_seen_danger,
        recent_heard_danger,
        agent.prev_danger_dist, // la dernière distance normalisée (mémoire immédiate)
    ]
}

fn agent_rl_learn_system(rl: Res<RLNet>) {
    let mut rl_inner = rl.inner.lock().unwrap();
    let batch_size = 32;
    let gamma = 0.99;
    if rl_inner.buffer.data.len() < batch_size {
        return;
    }
    let batch = rl_inner.buffer.sample(batch_size);

    let states_flat: Vec<f32> = batch.iter().flat_map(|exp| exp.state).collect();
    let next_states_flat: Vec<f32> = batch.iter().flat_map(|exp| exp.next_state).collect();
    let actions: Vec<usize> = batch.iter().map(|exp| exp.action).collect();
    let rewards: Vec<f32> = batch.iter().map(|exp| exp.reward).collect();
    let dones: Vec<bool> = batch.iter().map(|exp| exp.done).collect();

    let states_tensor = TensorData::new(states_flat, &[batch_size, 17]);
    let s = Tensor::<TrainingBackend, 2>::from_floats(states_tensor, &rl_inner.device);
    
    let next_states_tensor = TensorData::new(next_states_flat, &[batch_size, 17]);
    let ns = Tensor::<TrainingBackend, 2>::from_floats(next_states_tensor, &rl_inner.device);
    
    let q_pred = rl_inner.net.forward(s.clone());
    let q_next = rl_inner.target_net.forward(ns);
    if rl_inner.step % rl_inner.target_update_freq == 0 {
    rl_inner.target_net = rl_inner.net.clone(); // <--- Update du target network
    }
    let q_pred_data = q_pred.clone().into_data().into_vec();
    let q_next_data = q_next.into_data().into_vec().expect("Failed to get q_next_data");
    let mut targets = q_pred_data.expect("Failed to get q_pred_data").clone();

    for i in 0..batch_size {
        let max_next = q_next_data[i * 8..(i + 1) * 8]
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let target = rewards[i] + if dones[i] { 0.0 } else { gamma * max_next };
        targets[i * 8 + actions[i]] = target;
    }

    let targets_tensor_data = TensorData::new(targets, &[batch_size, 8]);
    let targets_tensor = Tensor::<TrainingBackend, 2>::from_floats(targets_tensor_data, &rl_inner.device);
    
    let loss = (q_pred - targets_tensor).powf_scalar(2.0).mean();
    let gradients = loss.backward();
    let grads = GradientsParams::from_grads(gradients, &rl_inner.net);
    
    let device = rl_inner.device.clone();
    let net = std::mem::replace(&mut rl_inner.net, DQN::new(14, 8, &device));
    let mut opt = std::mem::replace(&mut rl_inner.opt, AdamConfig::new().init());
    
    rl_inner.net = opt.step(LR, net, grads);
    rl_inner.opt = opt;
    if rl_inner.step % 1000 == 0 {
    let recent_rewards: Vec<f32> = rl_inner.buffer.data.iter().rev().take(1000).map(|e| e.reward).collect();
    let avg_reward = if recent_rewards.is_empty() { 0.0 } else { recent_rewards.iter().sum::<f32>() / recent_rewards.len() as f32 };
    let total_decay_steps = 10000;
    let epsilon = 0.1 + 0.9 * (-(rl_inner.step as f32) / total_decay_steps as f32).exp();
    println!(
        "[{}] Avg reward (dernier 1k): {:.3}, Buffer: {}, Epsilon: {:.3}",
        rl_inner.step,
        avg_reward,
        rl_inner.buffer.data.len(),
        epsilon
    );
}
}

const AUDIO_ZONE_SIZE: f32 = 200.0;
const MAX_SOUNDS_PER_FRAME: usize = 1;
fn play_sounds_system(
    mut communication_events: ResMut<CommunicationEvents>,
    mut commands: Commands,
    mut audio_sources: ResMut<Assets<AudioSource>>,
) {
    use std::collections::HashSet;
    let mut zones_done = HashSet::new();
    let mut count = 0;
    for event in &communication_events.0 {
        let zone = grid_cell(event.pos, AUDIO_ZONE_SIZE);
        if !zones_done.contains(&zone) {
            zones_done.insert(zone);
            count += 1;
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: SAMPLE_RATE as u32,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut wav_buffer = Vec::new();
            {
                let mut writer = hound::WavWriter::new(std::io::Cursor::new(&mut wav_buffer), spec)
                    .expect("Failed to create WAV writer");
                for sample in &event.audio.samples {
                    let sample_i16 = (sample * 32767.0).clamp(-32768.0, 32767.0) as i16;
                    writer.write_sample(sample_i16).expect("Failed to write WAV sample");
                }
                writer.finalize().expect("Failed to finalize WAV writer");
            }
            let audio_source = AudioSource { bytes: Arc::from(wav_buffer) };
            let handle = audio_sources.add(audio_source);
            let audio_duration = event.audio.samples.len() as f32 / SAMPLE_RATE;
            commands.spawn((
                AudioPlayer(handle),
                PlaybackSettings::ONCE.with_volume(Volume::Linear(0.5)),
                AudioCleanupTimer(Timer::from_seconds(audio_duration + 0.2, TimerMode::Once)),
            ));
            if count >= MAX_SOUNDS_PER_FRAME { break; }
        }
    }
    communication_events.0.clear();
}

fn grid_cell(pos: Vec2, cell_size: f32) -> (i32, i32) {
    (
        (pos.x / cell_size).floor() as i32,
        (pos.y / cell_size).floor() as i32,
    )
}
// Composant pour le nettoyage audio
#[derive(Component, Deref, DerefMut)]
struct AudioCleanupTimer(Timer);

fn cleanup_audio_players(
    mut commands: Commands,
    time: Res<Time>,
    mut query: Query<(Entity, &mut AudioCleanupTimer)>,
) {
    let mut count = 0;
    for (entity, mut timer) in &mut query {
        timer.0.tick(time.delta());
        if timer.0.finished() {
            commands.entity(entity).despawn();
        } else {
            count += 1;
        }
    }
    if count > 30 {
        println!("⚠️ Trop de sons simultanés: {}", count);
    }
}