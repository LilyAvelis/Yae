use crate::{
    State,
    abi::*,
    atlas::{F32, I32, Layout, MAX_PLANES, MAX_RANK, Plane, U8, U16, U32},
    dao::{self, Args, Command, Error, Token},
    fs::{Fs, MAX_BLOB_BYTES, MAX_LABEL_BYTES, MAX_NODES},
    pointwise,
    program::{
        self, MAX_NAME_BYTES, MAX_PROCESSES, MAX_PROGRAM_BYTES, MAX_PROGRAMS, MAX_RUN_STEPS,
    },
    reply::{Json, deva80},
    wave,
};

const PATH_BYTES: usize = 4 + 3 * (MAX_NODES - 1);
const DIRECTORY_PAGE: usize = 12;
const TERMINAL: u32 = 0;

pub enum Action {
    Complete(u32),
    Save,
}

pub fn dispatch(state: &mut State, request: &[u8], reply: &mut Reply) -> Result<Action, u32> {
    let (command, mut args) = dao::parse(request).map_err(parse_error)?;
    if command == Command::VolumeSave {
        args.finish().map_err(parse_error)?;
        return Ok(Action::Save);
    }
    let mut json = Json::new(reply);
    match command {
        Command::AddressCreate
        | Command::AddressBind
        | Command::AddressLabel
        | Command::AddressRemove
        | Command::AddressGrant
        | Command::AddressRead
        | Command::AddressList
        | Command::AddressDescribe
        | Command::AddressFind
        | Command::AddressExists
        | Command::AddressParent => address(state, command, &mut args, &mut json)?,
        Command::AtlasBind | Command::AtlasAppend | Command::AtlasShape | Command::AtlasCell => {
            atlas(&mut state.volume.fs, command, &mut args, &mut json)?
        }
        Command::AtlasWave => {
            let fs = &mut state.volume.fs;
            let node = lookup(fs, &mut args)?;
            let millis = number(&mut args)?;
            args.finish().map_err(parse_error)?;
            wave::prepare(fs, &mut state.wave, node, millis)?;
            json.raw("{\"格\":");
            json.number(wave::CELLS as u32);
            json.raw("}");
        }
        Command::AtlasProgram => {
            let fs = &mut state.volume.fs;
            let program = lookup(fs, &mut args)?;
            let target = lookup(fs, &mut args)?;
            let millis = number(&mut args)?;
            args.finish().map_err(parse_error)?;
            pointwise::prepare(fs, &mut state.pointwise, program, target, millis)?;
            json.raw("{\"格\":");
            json.number(wave::CELLS as u32);
            json.raw("}");
        }
        Command::ProgramInstall
        | Command::ProgramRun
        | Command::ProgramCancel
        | Command::ProgramStep
        | Command::ProgramStatus
        | Command::ProgramTrace
        | Command::ProgramList => programs(state, command, &mut args, &mut json)?,
        Command::HelpBranches | Command::HelpMeaning => help(command, &mut args, &mut json)?,
        Command::SystemStatus => {
            args.finish().map_err(parse_error)?;
            json.raw("{\"内核\":\"Rust\",\"驻留\":\"VRAM\"");
            field(&mut json, "卷版本", VOLUME_VERSION);
            field(&mut json, "驻留字节", core::mem::size_of::<State>() as u32);
            field(&mut json, "对象上限", (MAX_NODES - 1) as u32);
            field(&mut json, "对象字节上限", MAX_BLOB_BYTES as u32);
            field(&mut json, "程序上限", MAX_PROGRAMS as u32);
            field(&mut json, "进程上限", MAX_PROCESSES as u32);
            field(&mut json, "轴上限", MAX_RANK as u32);
            field(&mut json, "层上限", MAX_PLANES as u32);
            json.raw("}");
        }
        Command::VolumeSave
        | Command::MathInputs
        | Command::MathExecute
        | Command::MathBatch
        | Command::MathRead
        | Command::BrightInputs
        | Command::BrightSum
        | Command::BrightPreview
        | Command::BrightRead => return Err(INVALID),
    }
    if command == Command::AddressGrant {
        state.scheduler.run(
            &state.volume.programs,
            &mut state.volume.fs,
            MAX_RUN_STEPS as u32,
        )?;
    }
    Ok(Action::Complete(json.length()?))
}

fn parse_error(error: Error) -> u32 {
    match error {
        Error::UnknownCommand => UNKNOWN_COMMAND,
        Error::OutputTooSmall => TOO_LARGE,
        _ => INVALID,
    }
}

fn required<'a>(args: &mut Args<'a>) -> Result<Token<'a>, u32> {
    args.required().map_err(parse_error)
}

fn number(args: &mut Args<'_>) -> Result<u32, u32> {
    required(args)?.u32().map_err(parse_error)
}

fn optional_number(args: &mut Args<'_>, default: u32) -> Result<u32, u32> {
    args.next()
        .map_err(parse_error)?
        .map_or(Ok(default), |token| token.u32().map_err(parse_error))
}

fn decode<'a>(token: Token<'_>, output: &'a mut [u8]) -> Result<&'a [u8], u32> {
    let length = token.copy_utf8(output).map_err(parse_error)?;
    Ok(&output[..length])
}

fn lookup(fs: &Fs, args: &mut Args<'_>) -> Result<u32, u32> {
    let mut path = [0; PATH_BYTES];
    fs.lookup(TERMINAL, decode(required(args)?, &mut path)?)
}

fn address(
    state: &mut State,
    command: Command,
    args: &mut Args<'_>,
    json: &mut Json<'_>,
) -> Result<(), u32> {
    let fs = &mut state.volume.fs;
    let mut label = [0; MAX_LABEL_BYTES];
    let found = lookup(fs, args);
    if command == Command::AddressExists {
        args.finish().map_err(parse_error)?;
        match found {
            Ok(_) => json.raw("{\"存在\":true}"),
            Err(NOT_FOUND) => json.raw("{\"存在\":false}"),
            Err(other) => return Err(other),
        }
        return Ok(());
    }

    let node = found?;
    match command {
        Command::AddressCreate | Command::AddressFind | Command::AddressLabel => {
            let label = decode(required(args)?, &mut label)?;
            args.finish().map_err(parse_error)?;
            let result = match command {
                Command::AddressCreate => fs.create(TERMINAL, node, label)?,
                Command::AddressFind => fs.find(TERMINAL, node, label)?,
                _ => {
                    fs.rename(TERMINAL, node, label)?;
                    node
                }
            };
            object(json, fs, result, false)
        }
        Command::AddressBind => {
            let text = required(args)?;
            let mut bytes = [0; MAX_BLOB_BYTES];
            let (layout, length) = match args.next().map_err(parse_error)? {
                Some(hex) if text.raw() == "字节".as_bytes() => {
                    let length = hex.hex(&mut bytes).map_err(parse_error)?;
                    (Layout::linear(length as u32), length)
                }
                Some(_) => return Err(INVALID),
                None => {
                    let length = text.copy_utf8(&mut bytes).map_err(parse_error)?;
                    let layout = if length == 0 {
                        Layout::EMPTY
                    } else {
                        Layout::new(
                            &[length as u32],
                            &[Plane {
                                role: '文' as u32,
                                kind: U8,
                            }],
                        )?
                    };
                    (layout, length)
                }
            };
            args.finish().map_err(parse_error)?;
            fs.bind_atlas(TERMINAL, node, layout, &bytes[..length])?;
            object(json, fs, node, false)
        }
        Command::AddressGrant => {
            let mut name = [0; MAX_NAME_BYTES];
            let name = decode(required(args)?, &mut name)?;
            args.finish().map_err(parse_error)?;
            let reader = state.volume.programs.find(name)?;
            fs.grant(TERMINAL, node, reader)?;
            object(json, fs, node, false)
        }
        Command::AddressRemove => {
            args.finish().map_err(parse_error)?;
            let parent = fs.parent(node)?;
            fs.remove(TERMINAL, node)?;
            object(json, fs, parent, false)
        }
        Command::AddressParent => {
            args.finish().map_err(parse_error)?;
            object(json, fs, fs.parent(node)?, false)
        }
        Command::AddressRead | Command::AddressDescribe => {
            args.finish().map_err(parse_error)?;
            object(json, fs, node, command == Command::AddressRead)
        }
        Command::AddressList => {
            let mut next = optional_number(args, 0)?;
            args.finish().map_err(parse_error)?;
            json.raw("{\"子块\":[");
            let mut count = 0;
            while count < DIRECTORY_PAGE {
                let Some(child) = fs.child(TERMINAL, node, next) else {
                    break;
                };
                comma(json, count);
                object(json, fs, child, false)?;
                count += 1;
                next = child + 1;
            }
            json.raw("]");
            field(json, "后续", fs.child(TERMINAL, node, next).unwrap_or(0));
            json.raw("}");
            Ok(())
        }
        _ => Err(INVALID),
    }
}

fn object(json: &mut Json<'_>, fs: &Fs, node: u32, include_data: bool) -> Result<(), u32> {
    let mut path = [0; PATH_BYTES];
    let length = fs.path(node, &mut path)?;
    let (id, version) = fs.identity(node)?;
    let (atlas, data) = fs.atlas(TERMINAL, node)?;
    json.raw("{\"地址\":");
    json.text(&path[..length]);
    json.raw(",\"名称\":");
    json.text(fs.label(node)?);
    json.raw(",\"Deva\":");
    json.text(&deva80(id));
    field(json, "版本", version);
    field(json, "字节", data.len() as u32);
    json.raw(",\"图谱\":");
    shape(json, &atlas);
    if include_data {
        json.raw(",\"数据\":");
        json.hex(data);
        if data.len() <= 512
            && core::str::from_utf8(data).is_ok()
            && data
                .iter()
                .all(|&byte| byte >= 32 || matches!(byte, b'\n' | b'\r' | b'\t'))
        {
            json.raw(",\"文字\":");
            json.text(data);
        }
    }
    json.raw("}");
    Ok(())
}

fn atlas(
    fs: &mut Fs,
    command: Command,
    args: &mut Args<'_>,
    json: &mut Json<'_>,
) -> Result<(), u32> {
    let node = lookup(fs, args)?;
    match command {
        Command::AtlasBind => {
            let mut dimensions = [0; MAX_RANK];
            let rank = dao::atlas_shape(required(args)?, &mut dimensions).map_err(parse_error)?;
            let mut planes = [Plane { role: 0, kind: 0 }; MAX_PLANES];
            let mut count = 0;
            for spec in dao::atlas_planes(required(args)?).map_err(parse_error)? {
                *planes.get_mut(count).ok_or(TOO_LARGE)? = plane(spec.map_err(parse_error)?)?;
                count += 1;
            }
            let mut cells = [0; MAX_BLOB_BYTES];
            let length = required(args)?.hex(&mut cells).map_err(parse_error)?;
            args.finish().map_err(parse_error)?;
            let layout = Layout::new(&dimensions[..rank], &planes[..count])?;
            fs.bind_atlas(TERMINAL, node, layout, &cells[..length])?;
            object(json, fs, node, false)
        }
        Command::AtlasAppend => {
            let mut fields = dao::atlas_planes(required(args)?).map_err(parse_error)?;
            let added = plane(fields.next().ok_or(INVALID)?.map_err(parse_error)?)?;
            if fields.next().is_some() {
                return Err(INVALID);
            }
            let (layout, data) = fs.atlas(TERMINAL, node)?;
            let mut planes = [Plane { role: 0, kind: 0 }; MAX_PLANES];
            let count = layout.planes().len();
            planes[..count].copy_from_slice(layout.planes());
            *planes.get_mut(count).ok_or(FULL)? = added;
            let expanded = Layout::new(layout.dims(), &planes[..count + 1])?;
            let mut cells = [0; MAX_BLOB_BYTES];
            cells[..data.len()].copy_from_slice(data);
            let length = data.len()
                + required(args)?
                    .hex(&mut cells[data.len()..])
                    .map_err(parse_error)?;
            args.finish().map_err(parse_error)?;
            fs.bind_atlas(TERMINAL, node, expanded, &cells[..length])?;
            object(json, fs, node, false)
        }
        Command::AtlasShape => {
            args.finish().map_err(parse_error)?;
            let (layout, _) = fs.atlas(TERMINAL, node)?;
            shape(json, &layout);
            Ok(())
        }
        Command::AtlasCell => {
            let (layout, data) = fs.atlas(TERMINAL, node)?;
            let rank = layout.dims().len();
            if rank == 0 {
                return Err(INVALID);
            }
            let mut coordinates = [0; MAX_RANK];
            for coordinate in &mut coordinates[..rank] {
                *coordinate = number(args)?;
            }
            args.finish().map_err(parse_error)?;
            json.raw("{\"层\":[");
            for (index, plane) in layout.planes().iter().enumerate() {
                let value = layout.sample(data, &coordinates[..rank], index)?;
                comma(json, index);
                describe_plane(json, *plane);
                if plane.kind == F32 {
                    field(json, "位", value);
                } else {
                    json.raw(",\"值\":");
                    if plane.kind == I32 {
                        json.integer(value as i32);
                    } else {
                        json.number(value);
                    }
                }
                json.raw("}");
            }
            json.raw("]}");
            Ok(())
        }
        _ => Err(INVALID),
    }
}

fn plane(spec: dao::AtlasPlane<'_>) -> Result<Plane, u32> {
    let mut name = core::str::from_utf8(spec.name)
        .map_err(|_| INVALID)?
        .chars();
    let role = name
        .next()
        .filter(|value| !value.is_control())
        .ok_or(INVALID)?;
    if name.next().is_some() {
        return Err(INVALID);
    }
    let kind = match spec.kind {
        b"u8" => U8,
        b"u16" => U16,
        b"u32" => U32,
        b"i32" => I32,
        b"f32" => F32,
        _ => return Err(INVALID),
    };
    Ok(Plane {
        role: role as u32,
        kind,
    })
}

fn shape(json: &mut Json<'_>, layout: &Layout) {
    json.raw("{\"格式\":\"Yae\",\"尺寸\":[");
    for (index, extent) in layout.dims().iter().enumerate() {
        comma(json, index);
        json.number(*extent);
    }
    json.raw("],\"层\":[");
    for (index, plane) in layout.planes().iter().enumerate() {
        comma(json, index);
        describe_plane(json, *plane);
        json.raw("}");
    }
    json.raw("]}");
}

fn describe_plane(json: &mut Json<'_>, plane: Plane) {
    let role = char::from_u32(plane.role).unwrap_or('\u{fffd}');
    let kind = match plane.kind {
        U8 => "u8",
        U16 => "u16",
        U32 => "u32",
        I32 => "i32",
        _ => "f32",
    };
    json.raw("{\"名\":");
    json.text(role.encode_utf8(&mut [0; 4]).as_bytes());
    json.raw(",\"型\":");
    json.text(kind.as_bytes());
}

fn programs(
    state: &mut State,
    command: Command,
    args: &mut Args<'_>,
    json: &mut Json<'_>,
) -> Result<(), u32> {
    let fs = &mut state.volume.fs;
    let programs = &mut state.volume.programs;
    let scheduler = &mut state.scheduler;
    let mut name = [0; MAX_NAME_BYTES];
    match command {
        Command::ProgramInstall => {
            let name = decode(required(args)?, &mut name)?;
            let mut bytecode = [0; MAX_PROGRAM_BYTES];
            let length = required(args)?.hex(&mut bytecode).map_err(parse_error)?;
            args.finish().map_err(parse_error)?;
            let app = programs.install(name, &bytecode[..length])?;
            json.raw("{\"名称\":");
            json.text(name);
            field(json, "程序", app);
            json.raw("}");
        }
        Command::ProgramRun => {
            let mut apps = [0; MAX_PROCESSES];
            let mut pids = [0; MAX_PROCESSES];
            let mut count = 0;
            while let Some(token) = args.next().map_err(parse_error)? {
                let slot = apps.get_mut(count).ok_or(START_LIMIT)?;
                *slot = programs.find(decode(token, &mut name)?)?;
                count += 1;
            }
            scheduler.start_many(programs, &apps[..count], &mut pids[..count])?;
            let stats = scheduler.run(programs, fs, MAX_RUN_STEPS as u32)?;
            json.raw("{\"进程\":[");
            for (index, pid) in pids.into_iter().take(count).enumerate() {
                comma(json, index);
                process(json, scheduler.status(pid)?);
            }
            json.raw("],\"调度\":");
            statistics(json, stats);
            json.raw("}");
        }
        Command::ProgramStatus | Command::ProgramCancel => {
            let id = number(args)?;
            args.finish().map_err(parse_error)?;
            if command == Command::ProgramCancel {
                scheduler.cancel(id)?;
            }
            process(json, scheduler.status(id)?);
        }
        Command::ProgramStep => {
            let budget = optional_number(args, MAX_RUN_STEPS as u32)?;
            args.finish().map_err(parse_error)?;
            statistics(json, scheduler.run(programs, fs, budget)?);
        }
        Command::ProgramList => {
            args.finish().map_err(parse_error)?;
            json.raw("{\"程序\":[");
            let mut count = 0;
            for id in 1..=MAX_PROGRAMS as u32 {
                if let Ok(name) = programs.name(id) {
                    comma(json, count);
                    json.raw("{\"名称\":");
                    json.text(name);
                    field(json, "程序", id);
                    json.raw("}");
                    count += 1;
                }
            }
            json.raw("]}");
        }
        Command::ProgramTrace => {
            args.finish().map_err(parse_error)?;
            json.raw("{\"轨迹\":[");
            for index in 0..scheduler.trace_len() {
                let item = scheduler.trace(index)?;
                comma(json, index as usize);
                json.raw("{\"事件\":");
                json.text(event_name(item.event).as_bytes());
                field(json, "序", item.seq);
                field(json, "进程", item.pid);
                field(json, "值", item.arg);
                json.raw("}");
            }
            json.raw("]}");
        }
        _ => return Err(INVALID),
    }
    Ok(())
}

fn process(json: &mut Json<'_>, status: program::ProcessStatus) {
    let state = match status.state {
        program::READY => "就绪",
        program::WAITING => "等待",
        program::DONE => "完成",
        program::CANCELLED => "取消",
        _ => "失败",
    };
    json.raw("{\"状态\":");
    json.text(state.as_bytes());
    field(json, "进程", status.pid);
    field(json, "程序", status.app);
    field(json, "错误", status.error);
    field(json, "步数", status.steps);
    field(json, "拒写", status.denied);
    json.raw(",\"直方图\":[");
    for (index, value) in status.histogram.into_iter().enumerate() {
        comma(json, index);
        json.number(value);
    }
    json.raw("]}");
}

fn statistics(json: &mut Json<'_>, stats: program::RunStats) {
    json.raw("{\"执行\":");
    json.number(stats.executed);
    field(json, "就绪", stats.ready);
    field(json, "等待", stats.waiting);
    field(json, "完成", stats.done);
    field(json, "失败", stats.failed);
    field(json, "取消", stats.cancelled);
    json.raw("}");
}

fn event_name(event: u32) -> &'static str {
    match event {
        program::EVENT_START => "启动",
        program::EVENT_WAIT => "等待",
        program::EVENT_WAKE => "唤醒",
        program::EVENT_PUBLISH => "发布",
        program::EVENT_HISTOGRAM => "计数",
        program::EVENT_DENIED => "拒写",
        program::EVENT_EXIT => "退出",
        program::EVENT_CANCEL => "取消",
        _ => "失败",
    }
}

fn help(command: Command, args: &mut Args<'_>, json: &mut Json<'_>) -> Result<(), u32> {
    let mut route = [0; 9];
    if command == Command::HelpBranches {
        let prefix = args.next().map_err(parse_error)?;
        args.finish().map_err(parse_error)?;
        let prefix = match prefix {
            Some(token) => decode(token, &mut route)?,
            None => &[],
        };
        json.raw("{\"分支\":[");
        for (index, glyph) in dao::branches(prefix).map_err(parse_error)?.enumerate() {
            comma(json, index);
            json.text(glyph);
        }
        json.raw("]}");
    } else {
        let route = decode(required(args)?, &mut route)?;
        args.finish().map_err(parse_error)?;
        let found = Command::from_bytes(route).map_err(parse_error)?;
        json.raw("{\"命令\":");
        json.text(found.as_bytes());
        json.raw(",\"含义\":");
        json.text(found.description().as_bytes());
        json.raw("}");
    }
    Ok(())
}

fn comma(json: &mut Json<'_>, index: usize) {
    if index != 0 {
        json.raw(",");
    }
}

fn field(json: &mut Json<'_>, name: &str, value: u32) {
    json.raw(",");
    json.text(name.as_bytes());
    json.raw(":");
    json.number(value);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn help_reply<'a>(request: &[u8], reply: &'a mut Reply) -> Result<&'a str, u32> {
        let (command, mut args) = dao::parse(request).map_err(parse_error)?;
        let mut json = Json::new(reply);
        help(command, &mut args, &mut json)?;
        let length = json.length()? as usize;
        Ok(core::str::from_utf8(&reply.bytes[..length]).unwrap())
    }

    #[test]
    fn help_uses_the_dao_catalog_and_stable_statuses() {
        let mut reply = Reply {
            status: 0,
            kind: REPLY_JSON,
            len: 0,
            reserved: 0,
            bytes: [0; RESPONSE_BYTES],
        };
        assert_eq!(
            help_reply("查命支".as_bytes(), &mut reply),
            Ok(r#"{"分支":["作","查","算","通"]}"#)
        );
        assert_eq!(
            help_reply("查命支 无".as_bytes(), &mut reply),
            Ok(r#"{"分支":[]}"#)
        );
        assert_eq!(
            help_reply("查命支 查 图".as_bytes(), &mut reply),
            Err(INVALID)
        );
        assert_eq!(help_reply(b"", &mut reply), Err(UNKNOWN_COMMAND));
        assert_eq!(help_reply(&[0xff], &mut reply), Err(INVALID));
        assert_eq!(help_reply("查命义".as_bytes(), &mut reply), Err(INVALID));

        let mut request = *b"123456789 123456789";
        request[..9].copy_from_slice(Command::HelpMeaning.as_bytes());
        for &leaf in dao::COMMANDS {
            request[10..].copy_from_slice(leaf.as_bytes());
            let meaning = help_reply(&request, &mut reply).unwrap();
            assert!(meaning.contains(core::str::from_utf8(leaf.as_bytes()).unwrap()));
            assert!(meaning.contains(leaf.description()));
        }
    }
}
