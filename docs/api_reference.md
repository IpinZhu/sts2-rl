# STS2MCP API 速查

来源：STS2MCP mod（Gennadiyev/STS2MCP，MIT，适配 StS2 v0.103.2）。
基址 `http://localhost:15526`，无鉴权，仅本机使用。

## 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/v1/singleplayer?format=json` | 读取单机游戏状态 |
| POST | `/api/v1/singleplayer` | 执行动作，body `{"action":..., ...}`，返回 `{"status":"ok\|error","message":...}` |
| GET/POST | `/api/v1/multiplayer` | 联机（与单机互斥，误用返回 409） |
| GET | `/api/v1/profile` `/compendium` `/wiki?query=&item_type=&limit=` `/profiles` | 档案/图鉴/wiki/档位 |
| POST | `/api/v1/profiles` | 切换/删除档位 |

## 顶层字段

每个响应（`menu` 除外）含：`state_type`、`run{act,floor,ascension}`、`player{...}`、状态特有字段。

`state_type` 标识当前屏幕，决定可用动作。**状态里没有 `legal_actions` 字段，合法动作需客户端按 state_type + 状态内容推导**（见 `sts2_rl/legal_actions.py`）。

## state_type → 可用动作

| state_type | 屏幕 | 动作 |
|---|---|---|
| `menu` | 主菜单/子菜单/角色选择/弹窗 | `menu_select`(option) |
| `unknown` | 未识别 | 无 |
| `monster`/`elite`/`boss` | 战斗中 | `play_card`(card_index,target?) `use_potion`(slot,target?) `end_turn` |
| `hand_select` | 战斗内手牌选择 | `combat_select_card`(card_index) `combat_confirm_selection` |
| `rewards` | 战利品 | `claim_reward`(index) `proceed` |
| `card_reward` | 选牌加入牌组 | `select_card_reward`(card_index) `skip_card_reward` |
| `map` | 地图导航 | `choose_map_node`(index ∈ next_options) |
| `event` | 事件 | `choose_event_option`(index) `advance_dialogue` |
| `rest_site` | 篝火 | `choose_rest_option`(index) `proceed` |
| `shop`/`fake_merchant` | 商店 | `shop_purchase`(index) `proceed` |
| `treasure` | 宝箱 | `claim_treasure_relic`(index) `proceed` |
| `card_select` | 牌组选牌覆盖层 | `select_card`(index) `confirm_selection` `cancel_selection` |
| `bundle_select` | 牌束选择 | `select_bundle`(index) `confirm_bundle_selection` `cancel_bundle_selection` |
| `relic_select` | 遗物选择（boss遗物） | `select_relic`(index) `skip_relic_selection` |
| `crystal_sphere` | 水晶球小游戏 | `crystal_sphere_set_tool`(tool) `crystal_sphere_click_cell`(x,y) `crystal_sphere_proceed` |
| `game_over` | 局终 | `menu_select`(option=`main_menu`) |
| `overlay` | 未处理覆盖层 | 无（需手动） |

`use_potion`/`discard_potion` 在任何可用药水的状态都可用（战斗、地图、事件等）。

## 关键字段

**player**：`character,hp,max_hp,block,gold`；战斗专属 `energy,max_energy,hand[],draw_pile_count,discard_pile_count,exhaust_pile_count,draw_pile[],discard_pile[],exhaust_pile[],orbs[],orb_slots`；常驻 `status[](powers),relics[],potions[]{slot,can_use_in_combat,target_type},max_potion_slots`。

**card（手牌）**：`index,id,name,type(Attack/Skill/Power/Status/Curse),cost(字符串,"X"为X费),target_type(None/Self/AnyEnemy/AllEnemies...),can_play,unplayable_reason,is_upgraded`。

**battle**：`round,turn("player"|"enemy"),is_play_phase,enemies[]{entity_id,name,hp,max_hp,block,status[],intents[]{type,label,description}}`。`entity_id`（如 `"JAW_WORM_0"`）是 `play_card`/`use_potion` 的 `target` 值。

## 动作表示

每个合法动作表示为一个可直接 POST 的 dict，例如 `{"action":"play_card","card_index":0,"target":"JAW_WORM_0"}`。
RL/agent 的动作空间 = 合法动作列表的变长下标，mask=合法项。这与 API 一一对应。
